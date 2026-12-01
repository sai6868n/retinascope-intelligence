"""Preprocessing for the IDRiD segmentation model.

Deliberately a separate module from utils/preprocessing.py (the DR
classifier's preprocessing) rather than a shared function: the two
models were trained with different normalization. The DR classifier
expects raw [0,255] values (its EfficientNetB0 backbone rescales
internally). This segmentation model expects [0,1] — confirmed by
inspecting its layers, which include a Rescaling("input_to_255") layer
right after the input that scales back up to [0,255] before its own
EfficientNetB0 backbone. Feeding it [0,255] directly would double the
scale and silently corrupt every mask.

Steps, per README.txt / segmentation_config.json:
  1. Decode to RGB
  2. Resize to 768x768, bilinear
  3. Cast to float32
  4. Divide by 255
  5. Add batch dimension
"""
from __future__ import annotations

import io
import numpy as np
from PIL import Image, UnidentifiedImageError

TARGET_SIZE = (768, 768)


class InvalidImageError(Exception):
    pass


def load_and_preprocess_for_segmentation(file_bytes: bytes) -> tuple[np.ndarray, Image.Image]:
    """Returns (model_input, original_rgb_image).

    original_rgb_image is returned too (not just the array) because the
    service layer needs the original for building overlay visualizations
    at a consistent scale.
    """
    try:
        img = Image.open(io.BytesIO(file_bytes))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise InvalidImageError(
            "Could not read the uploaded file as an image. "
            "Please upload a JPEG, PNG, or WebP fundus photo."
        )

    img = img.convert("RGB")
    resized = img.resize(TARGET_SIZE, resample=Image.BILINEAR)

    arr = np.asarray(resized, dtype=np.float32) / 255.0  # [0,1]
    arr = np.expand_dims(arr, axis=0)  # (1, 768, 768, 3)
    return arr, img
