"""
Fundus image enhancement pipeline.

    ORIGINAL -> CLAHE -> illumination normalisation -> denoising -> ENHANCED

Each intermediate is returned so the UI can show the progression and a reviewer
can see exactly what each stage did.

CRITICAL INTEGRATION RULE
-------------------------
The enhanced image produced here is for visualisation and human review. It must
NOT be fed to the existing APTOS, IDRiD or DRIVE models. Those models were
trained on their own preprocessing of the original image; substituting a
differently-normalised input silently shifts their input distribution and
invalidates their reported performance. Comparing original-vs-enhanced
inference is a future validation experiment, not a default behaviour.

This module therefore never calls, imports or references any inference model.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import cv2
import numpy as np

from .config_loader import config_versions, enhancement_config
from .fov import resize_mask_to
from .image_io import LoadedImage, green_channel

PIPELINE_VERSION = "1.0.0"

STAGE_ORDER = ["original", "clahe", "illumination_normalized", "denoised", "enhanced"]


@dataclass
class EnhancementResult:
    stages: Dict[str, np.ndarray] = field(default_factory=dict)   # RGB uint8
    metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    structure: Dict[str, Any] = field(default_factory=dict)
    applied: Dict[str, bool] = field(default_factory=dict)
    processing_time_ms: float = 0.0

    @property
    def enhanced(self) -> np.ndarray:
        return self.stages["enhanced"]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pipeline": {
                "version": PIPELINE_VERSION,
                "stages": STAGE_ORDER,
                "applied": self.applied,
                "configVersions": config_versions(),
                "note": (
                    "Enhanced output is intended for visualisation and human review. "
                    "Downstream classification and segmentation models continue to receive "
                    "the original image through their own training preprocessing."
                ),
            },
            "metrics": {
                stage: {k: round(v, 3) for k, v in values.items()}
                for stage, values in self.metrics.items()
            },
            "structurePreservation": self.structure,
            "processingTimeMs": round(self.processing_time_ms, 1),
        }


# ---------------------------------------------------------------------------
# Individual stages
# ---------------------------------------------------------------------------

def apply_clahe(rgb: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    """
    CLAHE on the CIELAB L channel only.

    Applying CLAHE independently per RGB channel shifts the channels relative to
    one another and distorts fundus colour, which matters because clinicians
    read colour cues (haemorrhage red vs exudate yellow). Operating on L alone
    changes local contrast while leaving chromaticity intact.
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_channel = lab[:, :, 0]
    clahe = cv2.createCLAHE(
        clipLimit=float(cfg["clip_limit"]),
        tileGridSize=tuple(int(v) for v in cfg["tile_grid_size"]),
    )
    lab[:, :, 0] = clahe.apply(l_channel)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def normalize_illumination(rgb: np.ndarray, mask: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    """
    Flatten low-frequency illumination variation.

    A large Gaussian blur estimates the smooth illumination field. Dividing it
    out removes vignetting and lateral shading while leaving high-frequency
    retinal structure untouched. The correction is blended at `strength` rather
    than applied fully, because a full division flattens genuine anatomical
    brightness variation (the optic disc is legitimately bright) and can make
    the macula look pathologically pale.
    """
    h, w = rgb.shape[:2]
    kernel = int(round(min(h, w) * float(cfg["background_kernel_frac"])))
    kernel = max(int(cfg["min_background_kernel"]), kernel)
    if kernel % 2 == 0:
        kernel += 1

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_channel = lab[:, :, 0]

    background = cv2.GaussianBlur(l_channel, (kernel, kernel), 0)
    background = np.maximum(background, 1.0)

    valid = mask > 0
    if np.count_nonzero(valid) < 100:
        return rgb.copy()

    target = float(cfg["target_mean"])
    corrected = l_channel / background * target

    lo_p, hi_p = cfg["clip_percentiles"]
    lo = float(np.percentile(corrected[valid], lo_p))
    hi = float(np.percentile(corrected[valid], hi_p))
    if hi - lo < 1e-3:
        return rgb.copy()

    corrected = np.clip((corrected - lo) / (hi - lo) * 255.0, 0, 255)

    strength = float(cfg["strength"])
    blended = (1.0 - strength) * l_channel + strength * corrected

    lab[:, :, 0] = np.clip(blended, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def denoise(rgb: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    """
    Conservative edge-preserving denoising.

    Bilateral filtering is the default: it averages only over pixels of similar
    intensity, so vessel walls, microaneurysms and exudate boundaries survive
    while sensor noise in flat retinal background is suppressed. sigma_space is
    a fraction of the image diagonal so the behaviour does not change when the
    input resolution changes.
    """
    method = str(cfg.get("method", "bilateral")).lower()

    if method == "nlm":
        n = cfg["nlm"]
        return cv2.fastNlMeansDenoisingColored(
            rgb, None,
            float(n["h"]), float(n["h_color"]),
            int(n["template_window"]), int(n["search_window"]),
        )

    b = cfg["bilateral"]
    h, w = rgb.shape[:2]
    diagonal = float(np.hypot(h, w))
    sigma_space = max(float(b["min_sigma_space"]), diagonal * float(b["sigma_space_frac"]))
    diameter = int(b["diameter"]) or 0
    return cv2.bilateralFilter(
        rgb, diameter, float(b["sigma_color"]), float(sigma_space)
    )


# ---------------------------------------------------------------------------
# Technical (non-clinical) image metrics
# ---------------------------------------------------------------------------

def stage_metrics(rgb: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """
    Non-clinical technical descriptors for one pipeline stage.

    These demonstrate that visibility improved while structure was preserved.
    They say nothing about diagnostic performance and must not be presented as
    if they did.
    """
    from .visibility import shannon_entropy
    from .image_io import lab_l_channel

    valid = mask > 0
    if np.count_nonzero(valid) < 100:
        valid = np.ones(rgb.shape[:2], dtype=bool)

    lum = lab_l_channel(rgb)
    values = lum[valid].astype(np.float64)
    green = green_channel(rgb).astype(np.float32)

    sobel_x = cv2.Sobel(green, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(green, cv2.CV_32F, 0, 1, ksize=3)
    edge = float(np.mean(cv2.magnitude(sobel_x, sobel_y)[valid]))

    return {
        "meanIntensity": float(values.mean()),
        "stdIntensity": float(values.std()),
        "contrast": float(np.percentile(values, 95) - np.percentile(values, 5)),
        "entropy": shannon_entropy(lum[valid]),
        "edgeStrength": edge,
    }


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def _prepare_working(loaded: LoadedImage, max_long_side: int):
    rgb = loaded.rgb
    h, w = rgb.shape[:2]
    long_side = max(h, w)
    if long_side <= max_long_side:
        return rgb.copy(), 1.0
    scale = max_long_side / float(long_side)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA), scale


def enhance_fundus(
    loaded: LoadedImage,
    fov_mask: Optional[np.ndarray] = None,
    config: Dict[str, Any] = None,
) -> EnhancementResult:
    """
    Run the enhancement pipeline.

    `fov_mask` is the working-resolution mask from the quality engine; it is
    rescaled internally. Passing it is strongly preferred - without it,
    illumination normalisation estimates its background over the black surround
    and over-brightens the retinal periphery.

    The original image array is never modified.
    """
    start = time.perf_counter()
    cfg = config or enhancement_config()

    working, _scale = _prepare_working(
        loaded, int(cfg["working_resolution"]["max_long_side_px"])
    )
    h, w = working.shape[:2]

    if fov_mask is None:
        mask = np.full((h, w), 255, np.uint8)
    else:
        mask = resize_mask_to(fov_mask, h, w)

    mask_3ch = np.repeat((mask > 0)[:, :, None], 3, axis=2)
    preserve_mask = bool(cfg["output"].get("preserve_fov_mask", True))

    def _apply_mask(img: np.ndarray) -> np.ndarray:
        if not preserve_mask:
            return img
        return np.where(mask_3ch, img, 0).astype(np.uint8)

    stages: Dict[str, np.ndarray] = {"original": working}
    applied: Dict[str, bool] = {}

    current = working

    applied["clahe"] = bool(cfg["clahe"]["enabled"])
    current = _apply_mask(apply_clahe(current, cfg["clahe"])) if applied["clahe"] else current
    stages["clahe"] = current

    applied["illuminationNormalization"] = bool(cfg["illumination_normalization"]["enabled"])
    if applied["illuminationNormalization"]:
        current = _apply_mask(
            normalize_illumination(current, mask, cfg["illumination_normalization"])
        )
    stages["illumination_normalized"] = current

    applied["denoising"] = bool(cfg["denoising"]["enabled"])
    if applied["denoising"]:
        current = _apply_mask(denoise(current, cfg["denoising"]))
    stages["denoised"] = current

    stages["enhanced"] = current

    metrics = {name: stage_metrics(img, mask) for name, img in stages.items()}

    structure: Dict[str, Any] = {"enabled": False}
    sp_cfg = cfg.get("structure_preservation", {})
    if sp_cfg.get("enabled", False):
        original_edge = metrics["original"]["edgeStrength"]
        enhanced_edge = metrics["enhanced"]["edgeStrength"]
        ratio = enhanced_edge / original_edge if original_edge > 1e-6 else 0.0
        within = float(sp_cfg["min_edge_ratio"]) <= ratio <= float(sp_cfg["max_edge_ratio"])
        structure = {
            "enabled": True,
            "originalEdgeStrength": round(original_edge, 3),
            "enhancedEdgeStrength": round(enhanced_edge, 3),
            "edgeRatio": round(ratio, 3),
            "withinExpectedRange": bool(within),
            "acceptedRange": [sp_cfg["min_edge_ratio"], sp_cfg["max_edge_ratio"]],
            "flag": None if within else (
                "Enhancement substantially reduced fine-structure edge energy; review before use."
                if ratio < float(sp_cfg["min_edge_ratio"]) else
                "Enhancement substantially amplified edge energy, which may indicate noise "
                "amplification; review before use."
            ),
            "note": "Engineering safeguard, not a clinical guarantee.",
        }

    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return EnhancementResult(
        stages=stages,
        metrics=metrics,
        structure=structure,
        applied=applied,
        processing_time_ms=elapsed_ms,
    )
