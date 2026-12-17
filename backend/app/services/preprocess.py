import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_PIXELS = 25_000_000
MAX_SIDE = 2048


class ImageTooLarge(ValueError):
    pass


class InvalidImage(ValueError):
    pass


@dataclass
class PreprocessedImage:
    rgb: np.ndarray
    bgr: np.ndarray
    gray: np.ndarray


def decode_image(file_bytes: bytes) -> PreprocessedImage:
    try:
        with Image.open(io.BytesIO(file_bytes), formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ImageTooLarge("Image exceeds the 25 megapixel limit.")
            if getattr(image, "is_animated", False):
                raise InvalidImage("Please upload a still image.")
            image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
            rgb = np.array(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8)
    except (ImageTooLarge, InvalidImage):
        raise
    except Image.DecompressionBombError as exc:
        raise ImageTooLarge("Image exceeds the 25 megapixel limit.") from exc
    except (OSError, ValueError, SyntaxError, EOFError) as exc:
        raise InvalidImage("Upload a valid JPEG, PNG or WebP image.") from exc
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return PreprocessedImage(rgb=rgb, bgr=bgr, gray=gray)
