"""Preprocessing for the DRIVE vessel segmentation model.

A separate module from both utils/preprocessing.py (DR classifier) and
utils/segmentation_preprocessing.py (IDRiD) because the three models
were trained with DIFFERENT normalization -- confirmed per-model by
inspecting each one's own layers, never assumed to match its siblings:

  - DR classifier (APTOS):    expects raw [0,255] (EfficientNetB0
    backbone rescales internally).
  - IDRiD segmentation:       expects [0,1] (has its own "scale back up
    to 255" layer before its EfficientNetB0 backbone -- feeding it
    [0,255] directly would double the scale).
  - DRIVE vessel segmentation (this module): expects raw [0,255].
    Confirmed by unzipping drive_vessel_model.keras and reading its own
    config.json: the first substantive layer is Rescaling(scale=1/255),
    i.e. it does its own /255 internally, same convention as APTOS.
    There is a leading Rescaling(scale=1.0, offset=0.0) layer, which is
    a no-op placeholder, not a second normalization step.

Steps, per the model's own README.txt:
  1. Decode to RGB
  2. Resize to 512x512, bilinear
  3. Cast to float32
  4. Keep values in 0-255 range (do NOT divide by 255 -- the model does
     that itself)
  5. Add batch dimension
"""
from __future__ import annotations

import io
import numpy as np
from PIL import Image, UnidentifiedImageError

TARGET_SIZE = (512, 512)


class InvalidImageError(Exception):
    pass


def load_and_preprocess_for_vessels(file_bytes: bytes) -> tuple[np.ndarray, Image.Image]:
    """Returns (model_input, original_rgb_image).

    original_rgb_image is returned too (not just the array) because the
    service layer needs the original for building overlay visualizations
    and for resizing the predicted probability map back to the source
    image's own dimensions before thresholding.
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

    arr = np.asarray(resized, dtype=np.float32)  # raw [0,255] -- model rescales internally
    arr = np.expand_dims(arr, axis=0)  # (1, 512, 512, 3)
    return arr, img
