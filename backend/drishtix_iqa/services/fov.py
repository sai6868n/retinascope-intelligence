"""
Fundus field-of-view (FOV) detection.

A fundus photograph is a roughly circular retinal region on a dark surround.
Every quality metric in this module is computed inside that region only:
measuring focus or illumination over the black border produces numbers that
look fine while telling you nothing about the retina.

IMPORTANT: the mask produced here is an image-processing region of interest.
It is NOT a clinical or anatomical boundary and must never be presented as one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import cv2
import numpy as np

from .config_loader import quality_config
from .scoring import ramp_score


@dataclass
class FOVResult:
    mask: np.ndarray            # uint8 0/255, working resolution
    eroded_mask: np.ndarray     # uint8 0/255, rim removed
    detected: bool
    pixel_count: int
    total_pixels: int
    coverage_percent: float
    completeness: float         # FOV area / min-enclosing-circle area
    bbox: Dict[str, int]
    center: Dict[str, float]
    radius: float
    border_contact: Dict[str, bool]
    score: float
    status: str
    notes: list

    def bool_mask(self) -> np.ndarray:
        return self.mask > 0

    def bool_eroded(self) -> np.ndarray:
        return self.eroded_mask > 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detected": self.detected,
            "score": round(self.score, 1),
            "status": self.status,
            "coveragePercent": round(self.coverage_percent, 2),
            "completeness": round(self.completeness, 3),
            "pixelCount": int(self.pixel_count),
            "boundingBox": self.bbox,
            "center": {k: round(v, 1) for k, v in self.center.items()},
            "radius": round(self.radius, 1),
            "borderContact": self.border_contact,
            "notes": self.notes,
        }


def _binary_threshold(gray: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    """
    Separate retina from surround.

    Otsu is used first because it adapts to exposure. On images where the
    surround is not actually dark (an already-cropped fundus that fills the
    frame) Otsu can split the retina itself, so the resulting threshold is
    clamped into a plausible band and a fixed fallback is used if it lands
    outside.
    """
    k = int(cfg["blur_kernel"])
    if k % 2 == 0:
        k += 1
    blurred = cv2.GaussianBlur(gray, (k, k), 0)

    otsu_value, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    lo = float(cfg["min_absolute_threshold"])
    hi = float(cfg["max_absolute_threshold"])
    if otsu_value < lo or otsu_value > hi:
        thresh_value = float(cfg["otsu_fallback_threshold"])
    else:
        thresh_value = float(otsu_value)

    _, binary = cv2.threshold(blurred, thresh_value, 255, cv2.THRESH_BINARY)
    return binary


def _largest_component(binary: np.ndarray) -> Optional[np.ndarray]:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(np.argmax(areas)) + 1
    return (labels == largest).astype(np.uint8) * 255


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill interior holes (bright optic disc artefacts, specular spots)."""
    h, w = mask.shape
    flood = mask.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    return mask | cv2.bitwise_not(flood)


def detect_fov(working_rgb: np.ndarray, config: Dict[str, Any] = None) -> FOVResult:
    """Detect the retinal field of view on the working-resolution image."""
    cfg = (config or quality_config())["fov"]
    h, w = working_rgb.shape[:2]
    total = h * w
    notes = []

    # Max across channels is more robust than luminance here: a strongly
    # red-dominant retina stays bright in at least one channel while true
    # background stays dark in all three.
    gray = np.max(working_rgb, axis=2).astype(np.uint8)

    binary = _binary_threshold(gray, cfg)

    ksize = max(3, int(round(min(h, w) * float(cfg["morph_kernel_frac"]))))
    if ksize % 2 == 0:
        ksize += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    component = _largest_component(binary)

    detected = True
    if component is None:
        detected = False
        notes.append("No connected retinal region could be separated from the background.")
        mask = np.full((h, w), 255, np.uint8)
    else:
        mask = _fill_holes(component)
        coverage = 100.0 * float(np.count_nonzero(mask)) / total
        if coverage < float(cfg["min_plausible_coverage_percent"]):
            detected = False
            notes.append(
                "Detected retinal region was implausibly small; falling back to the full frame."
            )
            mask = np.full((h, w), 255, np.uint8)
        elif coverage > float(cfg["max_plausible_coverage_percent"]):
            # The image is already cropped to the retina with no surround.
            notes.append(
                "No dark surround detected; the image appears to be pre-cropped to the retinal region."
            )

    pixel_count = int(np.count_nonzero(mask))
    coverage_percent = 100.0 * pixel_count / total

    ys, xs = np.nonzero(mask)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bbox = {"x": x0, "y": y0, "width": x1 - x0 + 1, "height": y1 - y0 + 1}
    center = {"x": float(xs.mean()), "y": float(ys.mean())}

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        (cx, cy), radius = cv2.minEnclosingCircle(largest_contour)
        circle_area = np.pi * radius * radius
        completeness = float(pixel_count / circle_area) if circle_area > 0 else 0.0
        completeness = float(min(completeness, 1.0))
        center = {"x": float(cx), "y": float(cy)}
    else:
        radius = 0.5 * max(bbox["width"], bbox["height"])
        completeness = 0.0

    border = 2
    border_contact = {
        "left": bool(mask[:, :border].any()),
        "right": bool(mask[:, -border:].any()),
        "top": bool(mask[:border, :].any()),
        "bottom": bool(mask[-border:, :].any()),
    }

    erode_px = max(1, int(round(min(h, w) * float(cfg["erosion_frac"]))))
    erode_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1)
    )
    eroded = cv2.erode(mask, erode_kernel)
    if np.count_nonzero(eroded) < 0.05 * pixel_count:
        eroded = mask.copy()
        notes.append("FOV too small to erode safely; metrics use the uneroded mask.")

    cov_cfg = cfg["coverage_score"]
    comp_cfg = cfg["completeness_score"]
    coverage_sub = ramp_score(
        coverage_percent, cov_cfg["poor_below_percent"], cov_cfg["good_above_percent"]
    )
    completeness_sub = ramp_score(
        completeness, comp_cfg["poor_below"], comp_cfg["good_above"]
    )

    weights = cfg["subscore_weights"]
    score = coverage_sub * weights["coverage"] + completeness_sub * weights["completeness"]

    if score >= 70:
        status = "GOOD"
    elif score >= 45:
        status = "FAIR"
    else:
        status = "POOR"

    return FOVResult(
        mask=mask,
        eroded_mask=eroded,
        detected=detected,
        pixel_count=pixel_count,
        total_pixels=total,
        coverage_percent=coverage_percent,
        completeness=completeness,
        bbox=bbox,
        center=center,
        radius=float(radius),
        border_contact=border_contact,
        score=float(score),
        status=status,
        notes=notes,
    )


def resize_mask_to(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Scale a working-resolution FOV mask up to another resolution."""
    if mask.shape[0] == height and mask.shape[1] == width:
        return mask
    resized = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return (resized > 127).astype(np.uint8) * 255
