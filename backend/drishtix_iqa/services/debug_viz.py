"""
Optional debug visualisations.

These are diagnostic graphics for developers. They are written to separate
files and are never blended into the original or enhanced images, because the
enhanced image is a data product consumed elsewhere and must stay free of
annotation, labels and watermarks.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .image_quality_service import QualityResult

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_BG = (16, 18, 22)
_FG = (230, 235, 240)
_ACCENT = {"PASS": (110, 220, 140), "REVIEW_RECOMMENDED": (120, 200, 250),
           "RECAPTURE_REQUIRED": (110, 130, 250)}


def _panel(img: np.ndarray, size: int, title: str) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(size / w, (size - 28) / h)
    resized = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))
    canvas = np.full((size, size, 3), _BG, np.uint8)
    y0 = 28 + (size - 28 - resized.shape[0]) // 2
    x0 = (size - resized.shape[1]) // 2
    canvas[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized
    cv2.putText(canvas, title, (10, 19), _FONT, 0.45, _FG, 1, cv2.LINE_AA)
    return canvas


def _illumination_map(result: QualityResult, size: int) -> np.ndarray:
    grid = np.array(result.illumination.grid_means, dtype=np.float32)
    if grid.size == 0:
        return np.full((size, size, 3), _BG, np.uint8)
    valid = np.isfinite(grid)
    filled = np.where(valid, grid, np.nan)
    lo = np.nanmin(filled) if valid.any() else 0.0
    hi = np.nanmax(filled) if valid.any() else 1.0
    span = max(hi - lo, 1e-6)
    norm = np.clip((np.nan_to_num(filled, nan=lo) - lo) / span * 255.0, 0, 255).astype(np.uint8)
    # applyColorMap returns BGR; every panel in this module is RGB.
    colored = cv2.cvtColor(cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    colored[~valid] = _BG
    upscaled = cv2.resize(colored, (size, size - 28), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((size, size, 3), _BG, np.uint8)
    canvas[28:, :] = upscaled
    cv2.putText(canvas, "Illumination grid", (10, 19), _FONT, 0.45, _FG, 1, cv2.LINE_AA)
    return canvas


def _summary_panel(result: QualityResult, size: int) -> np.ndarray:
    canvas = np.full((size, size, 3), _BG, np.uint8)
    accent = _ACCENT.get(result.status, _FG)

    cv2.putText(canvas, "QUALITY SUMMARY", (10, 22), _FONT, 0.45, _FG, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{result.overall_score:.1f}", (10, 72), _FONT, 1.5, accent, 2, cv2.LINE_AA)
    cv2.putText(canvas, "/100", (118, 72), _FONT, 0.5, _FG, 1, cv2.LINE_AA)
    cv2.putText(canvas, result.status, (10, 98), _FONT, 0.5, accent, 1, cv2.LINE_AA)

    rows = [
        ("Focus", result.focus.score, result.focus.status),
        ("Illumination", result.illumination.score, result.illumination.status),
        ("FOV", result.fov.score, result.fov.status),
        ("Visibility", result.visibility.score, result.visibility.status),
    ]
    y = 128
    for label, score, status in rows:
        cv2.putText(canvas, label, (10, y), _FONT, 0.4, _FG, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{score:5.1f}  {status}", (size - 130, y), _FONT, 0.4, _FG, 1, cv2.LINE_AA)
        bar_w = int((size - 20) * score / 100.0)
        cv2.rectangle(canvas, (10, y + 6), (size - 10, y + 12), (40, 44, 50), -1)
        cv2.rectangle(canvas, (10, y + 6), (10 + bar_w, y + 12), accent, -1)
        y += 34

    y += 6
    cv2.putText(canvas, "Reasons:", (10, y), _FONT, 0.4, _FG, 1, cv2.LINE_AA)
    y += 18
    for reason in result.decision.reasons[:5]:
        for line in _wrap(reason, 46):
            if y > size - 26:
                break
            cv2.putText(canvas, line, (10, y), _FONT, 0.34, (185, 192, 200), 1, cv2.LINE_AA)
            y += 14

    cv2.putText(canvas, "Algorithmic assessment - not clinically validated",
                (10, size - 10), _FONT, 0.32, (130, 136, 145), 1, cv2.LINE_AA)
    return canvas


def _wrap(text: str, width: int):
    words, line, out = text.split(), "", []
    for word in words:
        candidate = f"{line} {word}".strip()
        if len(candidate) <= width:
            line = candidate
        else:
            out.append(line)
            line = word
    if line:
        out.append(line)
    return out


def build_quality_debug_image(result: QualityResult, panel_size: int = 320) -> np.ndarray:
    """
    Compose a 2x3 debug panel: original, FOV mask, focus ROI, illumination map,
    green channel and the numeric summary. Returned as RGB.
    """
    working = result.image.working_rgb
    mask = result.fov.mask
    eroded = result.fov.eroded_mask

    fov_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
    roi_vis = working.copy()
    contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(roi_vis, contours, -1, (80, 255, 190), 2)

    green = cv2.cvtColor(working[:, :, 1], cv2.COLOR_GRAY2RGB)

    panels = [
        _panel(working, panel_size, "Original (working res)"),
        _panel(fov_vis, panel_size, f"FOV mask  {result.fov.coverage_percent:.1f}%"),
        _panel(roi_vis, panel_size, "Metric ROI (eroded FOV)"),
        _illumination_map(result, panel_size),
        _panel(green, panel_size, "Green channel (focus input)"),
        _summary_panel(result, panel_size),
    ]

    top = np.hstack(panels[:3])
    bottom = np.hstack(panels[3:])
    return np.vstack([top, bottom])


def build_enhancement_debug_image(stages: dict, panel_size: int = 320) -> Optional[np.ndarray]:
    """Side-by-side strip of every enhancement stage. Returned as RGB."""
    order = ["original", "clahe", "illumination_normalized", "denoised", "enhanced"]
    available = [(name, stages[name]) for name in order if name in stages]
    if not available:
        return None
    panels = [_panel(img, panel_size, name.replace("_", " ").title())
              for name, img in available]
    return np.hstack(panels)
