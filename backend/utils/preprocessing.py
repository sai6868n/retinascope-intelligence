"""Preprocessing for the APTOS EfficientNetB0 model.

IMPORTANT: this model's backbone (keras.applications.EfficientNetB0 style)
has its own Rescaling + Normalization layers built into the saved graph
(confirmed by inspecting config.json — the efficientnetb0 sub-model's
first layers are InputLayer -> Rescaling -> Normalization -> Rescaling
before the stem conv). That means the model expects raw pixel values in
[0, 255] as float32 — NOT pre-divided by 255, and NOT ImageNet
mean/std-subtracted manually. Doing either of those here would silently
double-normalize and produce wrong predictions.

The only preprocessing this file does:
  1. Decode to RGB (drop alpha / convert grayscale)
  2. Resize to 224x224 (the model's trained input size)
  3. Cast to float32
  4. Add batch dimension

Augmentation layers (RandomFlip/RandomRotation/RandomZoom/RandomContrast)
are also part of the saved model, but Keras automatically no-ops them
when calling the model in inference mode — we don't need to (and must
not) replicate augmentation here.
"""
from __future__ import annotations

import io
import numpy as np
from PIL import Image, UnidentifiedImageError

TARGET_SIZE = (224, 224)  # (width, height) for PIL resize


class InvalidImageError(Exception):
    pass


def load_and_preprocess(file_bytes: bytes) -> np.ndarray:
    """Bytes -> model-ready float32 array of shape (1, 224, 224, 3)."""
    try:
        img = Image.open(io.BytesIO(file_bytes))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise InvalidImageError(
            "Could not read the uploaded file as an image. "
            "Please upload a JPEG, PNG, or WebP fundus photo."
        )

    img = img.convert("RGB")
    img = img.resize(TARGET_SIZE, resample=Image.BILINEAR)

    arr = np.asarray(img, dtype=np.float32)  # (224, 224, 3), range [0, 255]
    arr = np.expand_dims(arr, axis=0)         # (1, 224, 224, 3)
    return arr
