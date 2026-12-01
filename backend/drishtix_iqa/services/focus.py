"""
Focus / sharpness assessment.

Two complementary metrics are computed, both restricted to the eroded FOV:

  1. Variance of the Laplacian - second-derivative energy. Sensitive to fine
     detail, also very sensitive to noise.
  2. Tenengrad gradient energy (mean squared Sobel magnitude) - first-derivative
     energy. Less noise-sensitive, better behaved on smooth retinas.

Both are reported raw as well as normalised: the raw numbers are what you
recalibrate against, the normalised score is what the UI shows.

Two corrections matter and are applied here:

  * A 3x3 median prefilter. Without it, additive sensor noise inflates the
    Laplacian variance by orders of magnitude and a noisy image scores as
    sharper than a clean one. Measured on the stress set: clean synthetic
    fundus 43, the same image with sigma-26 noise 13035, the same noisy image
    after median prefilter 698. The filter removes most of the inflation while
    leaving blur discrimination intact.

  * An explicit noise estimate (Immerkaer) that discounts the focus score and
    raises its own flag. The median filter alone does not fully remove the
    inflation, and more importantly a noisy image genuinely is harder to grade,
    so the score should fall rather than merely stop rising.

There is no universal "Laplacian > 100 means sharp" threshold. The value scales
with resolution, camera and how much retina is in frame, which is why metrics
here are always computed at a fixed working resolution and the anchors live in
quality_config.json.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import cv2
import numpy as np

from .config_loader import quality_config
from .image_io import green_channel
from .scoring import log_ramp_score, ramp_score, status_from_bands, weighted_score

# Immerkaer kernel: the difference of two Laplacians. It annihilates locally
# linear image content, so what survives is dominated by additive noise.
_NOISE_KERNEL = np.array([[1, -2, 1],
                          [-2, 4, -2],
                          [1, -2, 1]], dtype=np.float32)


@dataclass
class FocusResult:
    score: float
    status: str
    laplacian_variance: float
    gradient_energy: float
    laplacian_subscore: float
    gradient_subscore: float
    raw_score: float
    noise_sigma: float
    noise_retention: float
    sampled_pixels: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": round(self.score, 1),
            "status": self.status,
            "laplacianVariance": round(self.laplacian_variance, 2),
            "gradientEnergy": round(self.gradient_energy, 2),
            "noiseSigma": round(self.noise_sigma, 2),
            "subscores": {
                "laplacian": round(self.laplacian_subscore, 1),
                "gradient": round(self.gradient_subscore, 1),
            },
            "noiseAdjustment": {
                "scoreBeforeNoiseDiscount": round(self.raw_score, 1),
                "retentionFactor": round(self.noise_retention, 3),
            },
            "sampledPixels": int(self.sampled_pixels),
        }


def estimate_noise_sigma(gray: np.ndarray, mask: np.ndarray) -> float:
    """
    Immerkaer fast noise estimate, restricted to the FOV.

    Returns an approximate additive noise standard deviation in intensity units.
    On clean fundus images this sits near zero; on visibly noisy captures it
    approaches the true noise sigma.
    """
    conv = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, _NOISE_KERNEL)
    values = np.abs(conv)[mask]
    if values.size == 0:
        return 0.0
    return float(np.sqrt(np.pi / 2.0) * values.mean() / 6.0)


def assess_focus(working_rgb: np.ndarray, eroded_fov: np.ndarray,
                 config: Dict[str, Any] = None) -> FocusResult:
    """
    Measure sharpness inside the eroded FOV.

    The mask is eroded by the caller specifically so the retinal rim - a
    near-step edge from black surround to bright retina - does not dominate the
    derivative statistics and make every image look perfectly sharp.
    """
    cfg = (config or quality_config())["focus"]

    gray_u8 = green_channel(working_rgb)
    mask = eroded_fov > 0
    sampled = int(np.count_nonzero(mask))

    if sampled < 100:
        return FocusResult(0.0, "POOR", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, sampled)

    noise_sigma = estimate_noise_sigma(gray_u8, mask)

    pre_cfg = cfg.get("median_prefilter", {})
    if pre_cfg.get("enabled", True):
        kernel = int(pre_cfg.get("kernel", 3))
        if kernel % 2 == 0:
            kernel += 1
        gray_u8 = cv2.medianBlur(gray_u8, kernel)

    gray = gray_u8.astype(np.float32)

    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    laplacian_variance = float(np.var(laplacian[mask]))

    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient_energy = float(np.mean((sobel_x * sobel_x + sobel_y * sobel_y)[mask]))

    lap_cfg = cfg["laplacian_variance"]
    grad_cfg = cfg["gradient_energy"]
    lap_sub = log_ramp_score(laplacian_variance, lap_cfg["poor_below"], lap_cfg["good_above"])
    grad_sub = log_ramp_score(gradient_energy, grad_cfg["poor_below"], grad_cfg["good_above"])

    raw_score = weighted_score(
        {"laplacian": lap_sub, "gradient": grad_sub}, cfg["subscore_weights"]
    )

    noise_cfg = cfg.get("noise", {})
    acceptable = float(noise_cfg.get("acceptable_sigma", 4.0))
    severe = float(noise_cfg.get("severe_sigma", 22.0))
    max_discount = float(noise_cfg.get("max_focus_discount", 0.65))
    # ramp_score with inverted anchors returns 100 at or below `acceptable`.
    noise_health = ramp_score(noise_sigma, severe, acceptable) / 100.0
    retention = 1.0 - max_discount * (1.0 - noise_health)

    score = raw_score * retention

    bands = cfg["status_bands"]
    status = status_from_bands(score, bands["good_at_or_above"], bands["fair_at_or_above"])

    return FocusResult(
        score=float(score),
        status=status,
        laplacian_variance=laplacian_variance,
        gradient_energy=gradient_energy,
        laplacian_subscore=lap_sub,
        gradient_subscore=grad_sub,
        raw_score=float(raw_score),
        noise_sigma=noise_sigma,
        noise_retention=float(retention),
        sampled_pixels=sampled,
    )
