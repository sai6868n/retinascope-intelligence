"""
Illumination assessment.

All statistics are computed on the CIELAB L* channel inside the eroded FOV.
The black surround is excluded throughout - including it would drag the mean
down on every image and make a well-exposed photograph look underexposed.

Three things are measured and scored separately:
  - exposure level      (is the retina too dark or too bright overall)
  - dynamic range       (is there enough tonal separation to see structure)
  - spatial uniformity  (is one side of the retina washed out or in shadow)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

from .config_loader import quality_config
from .image_io import lab_l_channel
from .scoring import band_score, penalty, ramp_score, status_from_bands, weighted_score


@dataclass
class IlluminationResult:
    score: float
    status: str
    mean_intensity: float
    median_intensity: float
    p5: float
    p95: float
    std_intensity: float
    dynamic_range: float
    dark_pixel_percent: float
    bright_pixel_percent: float
    uniformity: float           # 0-1, higher is more uniform
    uniformity_cv: float
    center_periphery_ratio: float
    grid_means: List[List[float]] = field(default_factory=list)
    subscores: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": round(self.score, 1),
            "status": self.status,
            "meanIntensity": round(self.mean_intensity, 2),
            "medianIntensity": round(self.median_intensity, 2),
            "p5Intensity": round(self.p5, 2),
            "p95Intensity": round(self.p95, 2),
            "stdIntensity": round(self.std_intensity, 2),
            "dynamicRange": round(self.dynamic_range, 2),
            "darkPixelPercent": round(self.dark_pixel_percent, 2),
            "brightPixelPercent": round(self.bright_pixel_percent, 2),
            "uniformity": round(self.uniformity, 3),
            "uniformityCv": round(self.uniformity_cv, 4),
            "centerPeripheryRatio": round(self.center_periphery_ratio, 3),
            "subscores": {k: round(v, 1) for k, v in self.subscores.items()},
        }


def _grid_uniformity(lum: np.ndarray, mask: np.ndarray, grid: int,
                     min_valid_fraction: float):
    """
    Coefficient of variation of regional mean intensity across a coarse grid.

    Cells that are mostly outside the FOV are discarded rather than counted as
    dark, which is what makes this measure uneven illumination instead of
    measuring the shape of the retinal disc.
    """
    h, w = lum.shape
    cell_h = max(1, h // grid)
    cell_w = max(1, w // grid)
    means: List[float] = []
    grid_means: List[List[float]] = []

    for gy in range(grid):
        row: List[float] = []
        for gx in range(grid):
            y0, y1 = gy * cell_h, (gy + 1) * cell_h if gy < grid - 1 else h
            x0, x1 = gx * cell_w, (gx + 1) * cell_w if gx < grid - 1 else w
            cell_mask = mask[y0:y1, x0:x1]
            cell_total = cell_mask.size
            valid = int(np.count_nonzero(cell_mask))
            if cell_total == 0 or valid / cell_total < min_valid_fraction:
                row.append(float("nan"))
                continue
            value = float(np.mean(lum[y0:y1, x0:x1][cell_mask]))
            row.append(value)
            means.append(value)
        grid_means.append(row)

    if len(means) < 2:
        return 0.0, grid_means

    arr = np.array(means, dtype=np.float64)
    mean_of_means = float(arr.mean())
    if mean_of_means <= 1e-6:
        return 1.0, grid_means
    return float(arr.std() / mean_of_means), grid_means


def _center_periphery_ratio(lum: np.ndarray, mask: np.ndarray) -> float:
    """Mean intensity of the inner half-radius over the outer annulus."""
    ys, xs = np.nonzero(mask)
    if ys.size < 100:
        return 1.0
    cy, cx = float(ys.mean()), float(xs.mean())
    dist = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2)
    r_max = float(dist.max())
    if r_max <= 0:
        return 1.0
    values = lum[ys, xs].astype(np.float64)
    inner = values[dist <= 0.5 * r_max]
    outer = values[dist >= 0.75 * r_max]
    if inner.size < 20 or outer.size < 20 or outer.mean() <= 1e-6:
        return 1.0
    return float(inner.mean() / outer.mean())


def assess_illumination(working_rgb: np.ndarray, eroded_fov: np.ndarray,
                        config: Dict[str, Any] = None) -> IlluminationResult:
    cfg = (config or quality_config())["illumination"]

    lum = lab_l_channel(working_rgb)
    mask = eroded_fov > 0
    values = lum[mask].astype(np.float64)

    if values.size < 100:
        return IlluminationResult(
            0.0, "POOR", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 1.0, 1.0
        )

    mean_intensity = float(values.mean())
    median_intensity = float(np.median(values))
    p5 = float(np.percentile(values, 5))
    p95 = float(np.percentile(values, 95))
    std_intensity = float(values.std())
    dynamic_range = p95 - p5

    dark_percent = 100.0 * float(np.count_nonzero(values < cfg["dark_pixel_value"])) / values.size
    bright_percent = 100.0 * float(np.count_nonzero(values > cfg["bright_pixel_value"])) / values.size

    uni_cfg = cfg["uniformity"]
    cv_value, grid_means = _grid_uniformity(
        lum, mask, int(uni_cfg["grid"]), float(uni_cfg["min_valid_cell_fraction"])
    )
    uniformity_sub = ramp_score(cv_value, uni_cfg["cv_poor_above"], uni_cfg["cv_good_below"])
    uniformity = uniformity_sub / 100.0

    cp_ratio = _center_periphery_ratio(lum, mask)

    target = cfg["target_mean"]
    exposure_sub = band_score(
        mean_intensity,
        target["ideal_low"], target["ideal_high"],
        target["hard_low"], target["hard_high"],
    )

    dr_cfg = cfg["dynamic_range"]
    dr_sub = ramp_score(dynamic_range, dr_cfg["poor_below"], dr_cfg["good_above"])

    subscores = {
        "exposure": exposure_sub,
        "dynamic_range": dr_sub,
        "uniformity": uniformity_sub,
    }
    score = weighted_score(subscores, cfg["subscore_weights"])

    # Excessive clipping in either direction is destructive regardless of how
    # well the averages look, so it is applied as a multiplicative penalty.
    score *= penalty(dark_percent, float(cfg["dark_pixel_percent_max"]))
    score *= penalty(bright_percent, float(cfg["bright_pixel_percent_max"]))

    bands = cfg["status_bands"]
    status = status_from_bands(score, bands["good_at_or_above"], bands["fair_at_or_above"])

    return IlluminationResult(
        score=float(score),
        status=status,
        mean_intensity=mean_intensity,
        median_intensity=median_intensity,
        p5=p5,
        p95=p95,
        std_intensity=std_intensity,
        dynamic_range=dynamic_range,
        dark_pixel_percent=dark_percent,
        bright_pixel_percent=bright_percent,
        uniformity=uniformity,
        uniformity_cv=cv_value,
        center_periphery_ratio=cp_ratio,
        grid_means=grid_means,
        subscores=subscores,
    )
