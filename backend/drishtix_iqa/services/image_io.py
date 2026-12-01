"""
Safe fundus image input handling.

Responsibilities:
  - read an image from bytes or path without trusting its declared type
  - normalise to 3-channel RGB uint8
  - preserve the original array untouched for every downstream consumer
  - derive a fixed working-resolution copy for quality metrics

The original image is never modified in place anywhere in this module.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

Image.MAX_IMAGE_PIXELS = 200_000_000  # decompression-bomb guard

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
SUPPORTED_PIL_FORMATS = {"JPEG", "PNG", "TIFF", "BMP", "WEBP", "MPO"}

MIN_DIMENSION = 64
MAX_ASPECT_RATIO = 4.0


class ImageLoadError(ValueError):
    """Raised when an input cannot be used as a fundus image."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class LoadedImage:
    """An immutable-by-convention container for the input image."""

    rgb: np.ndarray                 # original resolution, RGB uint8
    width: int
    height: int
    channels: int
    format: Optional[str]
    source_name: Optional[str] = None
    working_rgb: np.ndarray = field(default=None, repr=False)
    working_scale: float = 1.0      # working_size / original_size

    @property
    def working_shape(self) -> Tuple[int, int]:
        return self.working_rgb.shape[0], self.working_rgb.shape[1]


def _to_rgb_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint16:
        arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    elif arr.dtype in (np.float32, np.float64):
        finite = np.isfinite(arr)
        if not finite.all():
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        hi = float(arr.max()) if arr.size else 1.0
        arr = (arr / hi * 255.0) if hi > 1.5 else (arr * 255.0)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2RGB)
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ImageLoadError("INVALID_IMAGE", "Unsupported image channel layout.")

    return np.ascontiguousarray(arr)


def _make_working_copy(rgb: np.ndarray, long_side: int, min_long_side: int) -> Tuple[np.ndarray, float]:
    h, w = rgb.shape[:2]
    current_long = max(h, w)

    if current_long < min_long_side:
        scale = min_long_side / float(current_long)
        interp = cv2.INTER_CUBIC
    elif current_long > long_side:
        scale = long_side / float(current_long)
        interp = cv2.INTER_AREA
    else:
        return rgb.copy(), 1.0

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(rgb, (new_w, new_h), interpolation=interp), scale


def load_image(
    data: bytes = None,
    path: str = None,
    source_name: str = None,
    working_long_side: int = 1024,
    working_min_long_side: int = 256,
) -> LoadedImage:
    """
    Load and validate an image from raw bytes or a filesystem path.

    Content is decoded with Pillow, not trusted from the filename. Raises
    ImageLoadError with a stable machine-readable code on any failure.
    """
    if data is None and path is None:
        raise ImageLoadError("MISSING_FILE", "No image data or path was supplied.")

    if data is None:
        if not os.path.isfile(path):
            raise ImageLoadError("MISSING_FILE", f"File not found: {path}")
        with open(path, "rb") as fh:
            data = fh.read()
        source_name = source_name or os.path.basename(path)

    if not data:
        raise ImageLoadError("EMPTY_FILE", "The supplied image file is empty.")

    try:
        with Image.open(io.BytesIO(data)) as pil_img:
            fmt = pil_img.format
            if fmt not in SUPPORTED_PIL_FORMATS:
                raise ImageLoadError(
                    "UNSUPPORTED_FORMAT",
                    f"Image format '{fmt}' is not supported. Use JPG, PNG or TIFF.",
                )
            pil_img.load()
            arr = np.array(pil_img)
    except ImageLoadError:
        raise
    except UnidentifiedImageError:
        raise ImageLoadError("INVALID_IMAGE", "Unable to read the supplied image.")
    except OSError as exc:
        raise ImageLoadError("CORRUPT_IMAGE", f"The image file appears to be corrupted: {exc}")

    if arr.size == 0:
        raise ImageLoadError("EMPTY_IMAGE", "The supplied image contains no pixel data.")

    rgb = _to_rgb_uint8(arr)
    h, w = rgb.shape[:2]

    if min(h, w) < MIN_DIMENSION:
        raise ImageLoadError(
            "IMAGE_TOO_SMALL",
            f"Image is {w}x{h}. Minimum supported dimension is {MIN_DIMENSION} pixels.",
        )

    aspect = max(h, w) / float(min(h, w))
    if aspect > MAX_ASPECT_RATIO:
        raise ImageLoadError(
            "UNUSUAL_ASPECT_RATIO",
            f"Image aspect ratio {aspect:.2f}:1 is outside the supported range "
            f"(max {MAX_ASPECT_RATIO:.0f}:1). This does not look like a fundus photograph.",
        )

    working, scale = _make_working_copy(rgb, working_long_side, working_min_long_side)

    return LoadedImage(
        rgb=rgb,
        width=w,
        height=h,
        channels=rgb.shape[2],
        format=fmt,
        source_name=source_name,
        working_rgb=working,
        working_scale=scale,
    )


def lab_l_channel(rgb: np.ndarray) -> np.ndarray:
    """CIELAB L* rescaled to 0-255 uint8. Used for all illumination statistics."""
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0]


def green_channel(rgb: np.ndarray) -> np.ndarray:
    """
    Green channel, used for focus and structure metrics.

    The green channel carries the highest vessel-to-background contrast in
    colour fundus photography, so sharpness measured there tracks the
    structures a clinician actually needs to resolve.
    """
    return rgb[:, :, 1]
