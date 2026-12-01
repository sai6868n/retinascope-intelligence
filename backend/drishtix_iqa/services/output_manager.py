"""
Generated-output management.

Rules enforced here:
  - filenames are generated, never derived from user input
  - every request writes into its own directory keyed by a random request ID
  - the client receives relative URLs, never filesystem paths
  - old output directories are pruned by age

If the host DrishtiX backend already has an output manager, replace the body of
`public_url` and `request_dir` to delegate to it. Nothing else in this module
touches the filesystem.
"""

from __future__ import annotations

import os
import shutil
import time
import uuid
from typing import Any, Dict, Optional

import cv2
import numpy as np

_MODULE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUTPUT_ROOT = os.environ.get(
    "DRISHTIX_IQA_OUTPUT_DIR", os.path.join(_MODULE_ROOT, "outputs")
)
PUBLIC_URL_PREFIX = os.environ.get("DRISHTIX_IQA_URL_PREFIX", "/outputs")

VALID_SECTIONS = {"quality", "enhancement"}


def new_request_id() -> str:
    """Unguessable, collision-free identifier for one request's outputs."""
    return uuid.uuid4().hex


def request_dir(section: str, request_id: str, create: bool = True) -> str:
    if section not in VALID_SECTIONS:
        raise ValueError(f"Unknown output section: {section}")
    if not request_id.isalnum():
        raise ValueError("Invalid request id")
    path = os.path.join(OUTPUT_ROOT, section, request_id)
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def public_url(section: str, request_id: str, filename: str) -> str:
    return f"{PUBLIC_URL_PREFIX}/{section}/{request_id}/{filename}"


def save_rgb(
    rgb: np.ndarray,
    section: str,
    request_id: str,
    name: str,
    fmt: str = "png",
    jpeg_quality: int = 95,
) -> Dict[str, Any]:
    """
    Write an RGB array into this request's output directory.

    `name` is a caller-controlled stage label and is sanitised, not trusted.
    Returns a descriptor containing only the public URL.
    """
    safe_name = "".join(ch for ch in name if ch.isalnum() or ch in ("-", "_")) or "image"
    fmt = fmt.lower().lstrip(".")
    if fmt not in ("png", "jpg", "jpeg"):
        fmt = "png"

    filename = f"{safe_name}.{fmt}"
    directory = request_dir(section, request_id)
    full_path = os.path.join(directory, filename)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if fmt == "png":
        ok = cv2.imwrite(full_path, bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    else:
        ok = cv2.imwrite(full_path, bgr, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])

    if not ok:
        raise IOError(f"Failed to write output image: {filename}")

    return {
        "url": public_url(section, request_id, filename),
        "filename": filename,
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
    }


def save_mask(mask: np.ndarray, section: str, request_id: str, name: str) -> Dict[str, Any]:
    """Save a single-channel 0/255 mask as PNG."""
    rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
    return save_rgb(rgb, section, request_id, name, fmt="png")


def cleanup_old_outputs(max_age_hours: float = 24.0, section: Optional[str] = None) -> int:
    """
    Remove request directories older than `max_age_hours`.

    Intended to be called from a scheduled task or on startup. Returns the
    number of directories removed.
    """
    sections = [section] if section else sorted(VALID_SECTIONS)
    cutoff = time.time() - max_age_hours * 3600.0
    removed = 0

    for sec in sections:
        base = os.path.join(OUTPUT_ROOT, sec)
        if not os.path.isdir(base):
            continue
        for entry in os.listdir(base):
            path = os.path.join(base, entry)
            if not os.path.isdir(path):
                continue
            try:
                if os.path.getmtime(path) < cutoff:
                    shutil.rmtree(path, ignore_errors=True)
                    removed += 1
            except OSError:
                continue
    return removed


def ensure_output_dirs() -> None:
    for sec in sorted(VALID_SECTIONS):
        os.makedirs(os.path.join(OUTPUT_ROOT, sec), exist_ok=True)
