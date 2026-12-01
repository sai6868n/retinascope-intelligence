"""
Retinal visibility assessment.

Visibility is deliberately separate from field of view. An image can present a
full, well-centred retinal disc and still be unusable because it is hazy,
low-contrast, or veiled by media opacity. FOV asks "how much retina is in
frame"; visibility asks "how well can structure be seen in the retina that is
in frame".

Five measured properties feed the score:
  - global contrast      spread of intensity across the whole FOV
  - local contrast       high-frequency energy relative to a low-pass estimate
  - entropy              information content of the intensity histogram
  - edge strength        mean Sobel magnitude, a proxy for resolvable structure
  - valid pixel percent  fraction of FOV that is neither crushed nor blown out

None of these detect or exclude any medical finding. They describe the image.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

import cv2
import numpy as np

from .config_loader import quality_config
from .image_io import green_channel, lab_l_channel
from .scoring import ramp_score, status_from_bands, weighted_score


@dataclass
class VisibilityResult:
    score: float
    status: str
    global_contrast: float
    local_contrast: float
    entropy: float
    edge_strength: float
    valid_pixel_percent: float
    saturation_percent: float
    clipping_percent: float
    subscores: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": round(self.score, 1),
            "status": self.status,
            "globalContrast": round(self.global_contrast, 2),
            "localContrast": round(self.local_contrast, 2),
            "entropy": round(self.entropy, 3),
            "edgeStrength": round(self.edge_strength, 2),
            "validPixelPercent": round(self.valid_pixel_percent, 2),
            "saturationPercent": round(self.saturation_percent, 2),
            "clippingPercent": round(self.clipping_percent, 2),
            "subscores": {k: round(v, 1) for k, v in self.subscores.items()},
        }


def shannon_entropy(values: np.ndarray) -> float:
    """Shannon entropy in bits of a 256-bin intensity histogram."""
    if values.size == 0:
        return 0.0
    hist = np.bincount(values.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.0
    p = hist[hist > 0] / total
    return float(-(p * np.log2(p)).sum())


def assess_visibility(working_rgb: np.ndarray, eroded_fov: np.ndarray,
                      config: Dict[str, Any] = None) -> VisibilityResult:
    full_cfg = config or quality_config()
    cfg = full_cfg["retinal_visibility"]
    art_cfg = full_cfg["artifacts"]

    mask = eroded_fov > 0
    count = int(np.count_nonzero(mask))
    if count < 100:
        return VisibilityResult(0.0, "POOR", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    lum = lab_l_channel(working_rgb)
    green = green_channel(working_rgb).astype(np.float32)
    values = lum[mask].astype(np.float64)

    global_contrast = float(values.std())

    # Local contrast: RMS of the residual after removing low-frequency content.
    # This separates genuine fine structure from overall brightness spread, so a
    # hazy image with a wide histogram does not score as "detailed".
    low_pass = cv2.GaussianBlur(green, (0, 0), sigmaX=max(1.0, min(green.shape) * 0.01))
    residual = green - low_pass
    local_contrast = float(np.sqrt(np.mean(residual[mask] ** 2)))

    entropy = shannon_entropy(lum[mask])

    sobel_x = cv2.Sobel(green, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(green, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(sobel_x, sobel_y)
    edge_strength = float(np.mean(magnitude[mask]))

    near_black = int(np.count_nonzero(values < art_cfg["near_black_value"]))
    near_white = int(np.count_nonzero(values > art_cfg["near_white_value"]))
    valid_pixel_percent = 100.0 * (count - near_black - near_white) / count

    hsv = cv2.cvtColor(working_rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1][mask]
    val = hsv[:, :, 2][mask]
    saturated = np.logical_and(sat >= art_cfg["saturation_s_min"], val >= art_cfg["saturation_v_min"])
    saturation_percent = 100.0 * float(np.count_nonzero(saturated)) / count

    rgb_masked = working_rgb[mask]
    clipped = np.logical_or((rgb_masked <= 1).any(axis=1), (rgb_masked >= 254).any(axis=1))
    clipping_percent = 100.0 * float(np.count_nonzero(clipped)) / count

    subscores = {
        "global_contrast": ramp_score(
            global_contrast, cfg["global_contrast"]["poor_below"], cfg["global_contrast"]["good_above"]
        ),
        "local_contrast": ramp_score(
            local_contrast, cfg["local_contrast"]["poor_below"], cfg["local_contrast"]["good_above"]
        ),
        "entropy": ramp_score(
            entropy, cfg["entropy"]["poor_below"], cfg["entropy"]["good_above"]
        ),
        "edge_strength": ramp_score(
            edge_strength, cfg["edge_strength"]["poor_below"], cfg["edge_strength"]["good_above"]
        ),
        "valid_pixels": ramp_score(
            valid_pixel_percent, cfg["valid_pixel_percent"]["poor_below"],
            cfg["valid_pixel_percent"]["good_above"]
        ),
    }

    score = weighted_score(subscores, cfg["subscore_weights"])
    bands = cfg["status_bands"]
    status = status_from_bands(score, bands["good_at_or_above"], bands["fair_at_or_above"])

    return VisibilityResult(
        score=float(score),
        status=status,
        global_contrast=global_contrast,
        local_contrast=local_contrast,
        entropy=entropy,
        edge_strength=edge_strength,
        valid_pixel_percent=valid_pixel_percent,
        saturation_percent=saturation_percent,
        clipping_percent=clipping_percent,
        subscores=subscores,
    )
