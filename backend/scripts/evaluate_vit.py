import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.vit_stream import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained ViT on labeled dataset.")
    parser.add_argument("--data-dir", default="dataset", help="Directory with real/ and ai/")
    parser.add_argument("--weights", required=True, help="Path to trained .pth checkpoint")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    weights_path = Path(args.weights)
    if not data_dir.exists():
        raise SystemExit(f"Dataset directory missing: {data_dir}")
    if not weights_path.exists():
        raise SystemExit(f"Weights file missing: {weights_path}")

    tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    ds = datasets.ImageFolder(str(data_dir), transform=tf)
    if set(ds.classes) != {"ai", "real"}:
        raise SystemExit("Dataset must contain exactly the ai/ and real/ folders.")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ai_index = load_checkpoint(str(weights_path), device)

    total = 0
    correct = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        preds = torch.argmax(logits, dim=1)
        total += int(labels.size(0))
        correct += int(((preds == ai_index) == (labels == ds.class_to_idx["ai"])).sum().item())

    acc = correct / max(total, 1)
    print(f"Samples: {total}")
    print(f"Accuracy: {acc * 100:.2f}%")
    print(f"Classes: {ds.class_to_idx} | Model AI index: {ai_index}")


if __name__ == "__main__":
    main()
