"""
Artifact and clipping assessment.

This is a supporting warning layer, not a detector. It flags photographic
problems - overexposure, underexposure, saturation, clipping - that a human
operator can act on at the point of capture.

It must never be used to assert or exclude any medical finding. A bright
cluster of pixels is a bright cluster of pixels; this module does not know
whether it is an exudate, a reflection, or dust on the lens.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import cv2
import numpy as np

from .config_loader import quality_config
from .image_io import lab_l_channel


@dataclass
class ArtifactResult:
    near_black_percent: float
    near_white_percent: float
    saturation_percent: float
    clipping_percent: float
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nearBlackPercent": round(self.near_black_percent, 2),
            "nearWhitePercent": round(self.near_white_percent, 2),
            "saturationPercent": round(self.saturation_percent, 2),
            "clippingPercent": round(self.clipping_percent, 2),
            "warnings": self.warnings,
        }


def assess_artifacts(working_rgb: np.ndarray, eroded_fov: np.ndarray,
                     config: Dict[str, Any] = None) -> ArtifactResult:
    cfg = (config or quality_config())["artifacts"]

    mask = eroded_fov > 0
    count = int(np.count_nonzero(mask))
    if count < 100:
        return ArtifactResult(0.0, 0.0, 0.0, 0.0, ["Insufficient retinal area to assess artifacts."])

    lum = lab_l_channel(working_rgb)[mask].astype(np.float64)

    near_black_percent = 100.0 * float(np.count_nonzero(lum < cfg["near_black_value"])) / count
    near_white_percent = 100.0 * float(np.count_nonzero(lum > cfg["near_white_value"])) / count

    hsv = cv2.cvtColor(working_rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1][mask]
    val = hsv[:, :, 2][mask]
    saturated = np.logical_and(sat >= cfg["saturation_s_min"], val >= cfg["saturation_v_min"])
    saturation_percent = 100.0 * float(np.count_nonzero(saturated)) / count

    rgb_masked = working_rgb[mask]
    clipped = np.logical_or((rgb_masked <= 1).any(axis=1), (rgb_masked >= 254).any(axis=1))
    clipping_percent = 100.0 * float(np.count_nonzero(clipped)) / count

    warnings: List[str] = []
    if near_white_percent > cfg["warn_near_white_percent"]:
        warnings.append(
            f"Possible overexposure: {near_white_percent:.1f}% of the retinal area is near-white."
        )
    if near_black_percent > cfg["warn_near_black_percent"]:
        warnings.append(
            f"Possible underexposure: {near_black_percent:.1f}% of the retinal area is near-black."
        )
    if clipping_percent > cfg["warn_clipping_percent"]:
        warnings.append(
            f"Intensity clipping detected in {clipping_percent:.1f}% of the retinal area; "
            "tonal detail is lost in those regions."
        )
    if saturation_percent > cfg["warn_saturation_percent"]:
        warnings.append(
            f"High colour saturation across {saturation_percent:.1f}% of the retinal area; "
            "this may indicate flash reflection or a capture artifact."
        )

    return ArtifactResult(
        near_black_percent=near_black_percent,
        near_white_percent=near_white_percent,
        saturation_percent=saturation_percent,
        clipping_percent=clipping_percent,
        warnings=warnings,
    )
