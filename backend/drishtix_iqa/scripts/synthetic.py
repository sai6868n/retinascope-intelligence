"""
Synthetic fundus generation and controlled degradation.

Two purposes:

1. `make_synthetic_fundus` produces a plausible fundus-like image so the module
   can be exercised and unit-tested without shipping or downloading any real
   retinal data. These are NOT retinal images and carry no clinical meaning
   whatsoever - they exist purely to drive the image-processing code.

2. `degrade` applies controlled, reproducible degradations to any image, real
   or synthetic. This is what the stress test and the focus calibration use.
   Applied to real fundus images from a locally available dataset, it gives you
   a ground-truth-ordered series (original is sharper than mild blur is sharper
   than severe blur) against which thresholds can be set.

Nothing here constitutes clinical validation.
"""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

DEGRADATIONS = [
    "original",
    "mild_blur",
    "moderate_blur",
    "severe_blur",
    "darkened",
    "overexposed",
    "low_contrast",
    "cropped_fov",
    "noisy",
    "uneven_illumination",
]

BLUR_STRENGTH = {"mild_blur": 1.6, "moderate_blur": 4.0, "severe_blur": 9.0}


def make_synthetic_fundus(size: int = 1024, seed: int = 0,
                          disc_side: str = "right") -> np.ndarray:
    """
    Generate a fundus-like RGB image: circular retinal disc on black surround,
    warm background gradient, branching vessel tree, bright optic disc, darker
    macula, fine texture.
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.float32)

    cy = cx = size / 2.0
    radius = size * 0.46
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    fov = dist <= radius

    # Warm retinal background with gentle radial falloff.
    falloff = np.clip(1.0 - (dist / radius) ** 2 * 0.45, 0.0, 1.0)
    img[:, :, 0] = 196 * falloff
    img[:, :, 1] = 104 * falloff
    img[:, :, 2] = 64 * falloff

    # Choroidal texture.
    texture = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
    texture = cv2.GaussianBlur(texture, (0, 0), size * 0.012)
    texture /= max(texture.std(), 1e-6)
    img += (texture * 7.0)[:, :, None]

    # Optic disc.
    disc_x = cx + (radius * 0.55 if disc_side == "right" else -radius * 0.55)
    disc_r = radius * 0.13
    disc_d = np.sqrt((yy - cy) ** 2 + (xx - disc_x) ** 2)
    disc = np.clip(1.0 - disc_d / disc_r, 0.0, 1.0) ** 0.6
    img[:, :, 0] += disc * 55
    img[:, :, 1] += disc * 110
    img[:, :, 2] += disc * 90

    # Macula.
    mac_d = np.sqrt((yy - cy) ** 2 + (xx - cx + radius * 0.05) ** 2)
    macula = np.clip(1.0 - mac_d / (radius * 0.22), 0.0, 1.0) ** 1.5
    img -= (macula * 38)[:, :, None]

    # Vessel tree: recursive branching from the disc.
    vessels = np.zeros((size, size), np.float32)
    direction = -1.0 if disc_side == "right" else 1.0

    def branch(x, y, angle, length, width, depth):
        if depth > 5 or length < size * 0.015 or width < 0.6:
            return
        steps = max(4, int(length / 3))
        px, py = x, y
        local_angle = angle
        for _ in range(steps):
            local_angle += rng.normal(0, 0.10)
            nx = px + 3 * np.cos(local_angle)
            ny = py + 3 * np.sin(local_angle)
            cv2.line(vessels, (int(px), int(py)), (int(nx), int(ny)), 1.0,
                     max(1, int(round(width))), cv2.LINE_AA)
            px, py = nx, ny
        for sign in (-1, 1):
            if rng.random() < 0.92:
                branch(px, py, local_angle + sign * rng.uniform(0.25, 0.65),
                       length * rng.uniform(0.55, 0.78),
                       width * rng.uniform(0.6, 0.8), depth + 1)

    for k in range(6):
        base_angle = np.pi * (0.5 + k / 6.0) if direction < 0 else np.pi * (1.5 + k / 6.0)
        branch(disc_x, cy, base_angle + rng.normal(0, 0.3), radius * 0.55,
               size * 0.0075, 0)

    vessels = cv2.GaussianBlur(vessels, (0, 0), 0.9)
    vessels = np.clip(vessels, 0, 1)
    img[:, :, 0] -= vessels * 95
    img[:, :, 1] -= vessels * 78
    img[:, :, 2] -= vessels * 46

    img = np.clip(img, 0, 255)
    img[~fov] = 0
    return img.astype(np.uint8)


def _fov_from_image(img: np.ndarray) -> np.ndarray:
    gray = np.max(img, axis=2)
    return gray > 12


def degrade(img: np.ndarray, condition: str, rng_seed: int = 0) -> np.ndarray:
    """Apply one named degradation. Deterministic for a given seed."""
    rng = np.random.default_rng(rng_seed)
    out = img.copy()

    if condition == "original":
        return out

    if condition in BLUR_STRENGTH:
        sigma = BLUR_STRENGTH[condition] * (img.shape[0] / 1024.0)
        blurred = cv2.GaussianBlur(out, (0, 0), sigma)
        fov = _fov_from_image(img)
        return np.where(fov[:, :, None], blurred, 0).astype(np.uint8)

    if condition == "darkened":
        return np.clip(out.astype(np.float32) * 0.28, 0, 255).astype(np.uint8)

    if condition == "overexposed":
        fov = _fov_from_image(img)
        bright = np.clip(out.astype(np.float32) * 2.6 + 55, 0, 255)
        return np.where(fov[:, :, None], bright, 0).astype(np.uint8)

    if condition == "low_contrast":
        fov = _fov_from_image(img)
        flat = np.clip((out.astype(np.float32) - 128) * 0.22 + 138, 0, 255)
        return np.where(fov[:, :, None], flat, 0).astype(np.uint8)

    if condition == "cropped_fov":
        h, w = out.shape[:2]
        # Keep a corner slice so the retinal disc is truncated on two sides.
        cropped = out[: int(h * 0.55), : int(w * 0.55)]
        return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    if condition == "noisy":
        fov = _fov_from_image(img)
        noise = rng.normal(0, 26, out.shape).astype(np.float32)
        noisy = np.clip(out.astype(np.float32) + noise, 0, 255)
        return np.where(fov[:, :, None], noisy, 0).astype(np.uint8)

    if condition == "uneven_illumination":
        h, w = out.shape[:2]
        gradient = np.linspace(1.55, 0.22, w, dtype=np.float32)[None, :]
        gradient = np.repeat(gradient, h, axis=0)
        gradient *= np.linspace(1.18, 0.82, h, dtype=np.float32)[:, None]
        fov = _fov_from_image(img)
        shaded = np.clip(out.astype(np.float32) * gradient[:, :, None], 0, 255)
        return np.where(fov[:, :, None], shaded, 0).astype(np.uint8)

    raise ValueError(f"Unknown degradation condition: {condition}")


def blur_series(img: np.ndarray) -> Dict[str, Tuple[np.ndarray, float]]:
    """Original plus the three blur levels, with the sigma actually applied."""
    series = {"original": (img.copy(), 0.0)}
    for name, strength in BLUR_STRENGTH.items():
        sigma = strength * (img.shape[0] / 1024.0)
        series[name] = (degrade(img, name), sigma)
    return series
