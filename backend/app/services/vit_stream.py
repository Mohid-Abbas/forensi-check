import os
import pickle
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    import torch


class ModelConfigurationError(RuntimeError):
    pass


def load_checkpoint(weights_path: str, device: "torch.device | str") -> tuple["torch.nn.Module", int]:
    import torch
    from torchvision import models

    try:
        loaded = torch.load(weights_path, map_location="cpu", weights_only=True)
        if not isinstance(loaded, dict):
            raise ValueError("Expected a state dictionary or a checkpoint bundle.")
        state = loaded.get("model_state_dict", loaded)
        mapping = loaded.get("class_to_idx", {"ai": 0, "real": 1})
        if mapping not in ({"ai": 0, "real": 1}, {"ai": 1, "real": 0}):
            raise ValueError("Invalid ai/real class mapping.")
        override = os.getenv("FORENSICHECK_AI_CLASS_INDEX", "").strip()
        if override and override not in ("0", "1"):
            raise ValueError("FORENSICHECK_AI_CLASS_INDEX must be 0 or 1.")
        ai_index = int(override or mapping["ai"])

        model = models.vit_b_16(weights=None, num_classes=2)
        model.load_state_dict(state, strict=True)
        return model.to(device).eval(), ai_index
    except (OSError, RuntimeError, TypeError, ValueError, EOFError, pickle.UnpicklingError, IndexError) as exc:
        raise ModelConfigurationError(f"Cannot load forensic checkpoint: {exc}") from exc


@dataclass
class VitResult:
    ai_probability: float
    detail: str
    confidence_map: np.ndarray
    is_calibrated: bool


class ViTClassifier:
    def __init__(self) -> None:
        self.model = None
        weights_path = os.getenv("FORENSICHECK_VIT_WEIGHTS", "").strip()
        if not weights_path:
            return
        import torch
        from torchvision import transforms

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.ai_class_index = load_checkpoint(weights_path, self.device)
        self.tf = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def infer(self, rgb: np.ndarray) -> VitResult:
        if self.model is not None:
            import torch

            tensor = self.tf(rgb).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=1).detach().cpu().numpy()[0]
            ai_probability = float(probs[self.ai_class_index])
            if not np.isfinite(ai_probability):
                raise ModelConfigurationError("The model produced a non-finite score.")
            detail = (
                f"ViT AI probability={ai_probability:.2f} "
                f"(fine-tuned checkpoint, ai_class_index={self.ai_class_index})."
            )
        else:
            # Without a forensic checkpoint, avoid random/unreliable class decisions.
            ai_probability = 0.5
            detail = "No checkpoint loaded. The neutral value of 0.50 is a placeholder."

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        edges = cv2.Laplacian(gray, cv2.CV_32F)
        edge_map = cv2.normalize(np.abs(edges), None, 0.0, 1.0, cv2.NORM_MINMAX)
        confidence_map = np.clip(edge_map * max(ai_probability, 0.35), 0.0, 1.0)
        return VitResult(
            ai_probability=ai_probability,
            detail=detail,
            confidence_map=confidence_map,
            is_calibrated=self.model is not None,
        )


@lru_cache(maxsize=1)
def get_vit_classifier() -> ViTClassifier:
    return ViTClassifier()
