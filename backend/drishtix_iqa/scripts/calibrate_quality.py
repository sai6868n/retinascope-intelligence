#!/usr/bin/env python3
"""
Focus calibration utility.

Runs a set of reference fundus images through the focus metrics at their
original sharpness and under three levels of synthetic Gaussian blur, records
the distributions, and suggests threshold anchors.

Why this exists: there is no universal Laplacian-variance threshold. The value
depends on sensor resolution, optics, how much retina fills the frame and how
much texture the retina has. Any fixed number copied from a paper or a blog
post will be wrong for your data. This script produces the numbers you should
actually put in quality_config.json.

Usage:
    python -m drishtix_iqa.scripts.calibrate_quality \\
        --input-dir /path/to/good/fundus/images \\
        --output focus_calibration.csv

The suggested anchors are placed so that clearly sharp images land near the top
of the range and moderately blurred images land near the bottom:

    poor_below  = high percentile of the moderate-blur distribution
    good_above  = low  percentile of the original distribution

IMPORTANT: synthetic blur is not clinical defocus and this is not clinical
validation. It is an engineering procedure for choosing thresholds that
separate sharp from blurred on your own equipment.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from glob import glob

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from drishtix_iqa.scripts.synthetic import BLUR_STRENGTH, degrade  # noqa: E402
from drishtix_iqa.services.config_loader import quality_config  # noqa: E402
from drishtix_iqa.services.focus import assess_focus, estimate_noise_sigma  # noqa: E402
from drishtix_iqa.services.fov import detect_fov  # noqa: E402
from drishtix_iqa.services.image_io import green_channel, load_image  # noqa: E402

CONDITIONS = ["original", "mild_blur", "moderate_blur", "severe_blur"]

FIELDS = [
    "image_id", "condition", "blur_strength",
    "laplacian_variance", "gradient_energy", "noise_sigma",
    "focus_score", "focus_status",
]


def collect_images(input_dir: str):
    paths = []
    for pattern in ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"):
        paths.extend(sorted(glob(os.path.join(input_dir, pattern))))
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Focus metric calibration")
    parser.add_argument("--input-dir", default="drishtix_iqa/sample_data")
    parser.add_argument("--output", default="focus_calibration.csv")
    parser.add_argument("--suggest-output", default="focus_calibration_suggestion.json")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    paths = collect_images(args.input_dir)
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        print(f"No images found in {args.input_dir}", file=sys.stderr)
        return 1

    cfg = quality_config()
    rows = []

    for path in paths:
        image_id = os.path.splitext(os.path.basename(path))[0]
        base = load_image(path=path).rgb

        for condition in CONDITIONS:
            strength = 0.0 if condition == "original" else BLUR_STRENGTH[condition]
            degraded = degrade(base, condition)

            ok, buffer = cv2.imencode(".png", cv2.cvtColor(degraded, cv2.COLOR_RGB2BGR))
            if not ok:
                continue
            loaded = load_image(data=buffer.tobytes())
            fov = detect_fov(loaded.working_rgb, cfg)
            focus = assess_focus(loaded.working_rgb, fov.eroded_mask, cfg)
            noise = estimate_noise_sigma(
                green_channel(loaded.working_rgb), fov.eroded_mask > 0
            )

            rows.append({
                "image_id": image_id,
                "condition": condition,
                "blur_strength": round(strength, 2),
                "laplacian_variance": round(focus.laplacian_variance, 3),
                "gradient_energy": round(focus.gradient_energy, 3),
                "noise_sigma": round(noise, 3),
                "focus_score": round(focus.score, 2),
                "focus_status": focus.status,
            })
            print(f"{image_id:28s} {condition:16s} "
                  f"lap={focus.laplacian_variance:10.2f} "
                  f"grad={focus.gradient_energy:10.2f} "
                  f"score={focus.score:6.2f}")

    with open(args.output, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {args.output}")

    suggestion = _suggest(rows)
    with open(args.suggest_output, "w", encoding="utf-8") as fh:
        json.dump(suggestion, fh, indent=2)

    print("\nSuggested anchors for quality_config.json -> focus")
    print("-" * 64)
    print(json.dumps(suggestion["suggested"], indent=2))
    print("\nCurrent configured anchors")
    print(json.dumps({
        "laplacian_variance": cfg["focus"]["laplacian_variance"],
        "gradient_energy": cfg["focus"]["gradient_energy"],
    }, indent=2))
    print("\nThese are engineering anchors derived from synthetic blur. "
          "They are not clinically validated thresholds.")
    return 0


def _distribution(rows, condition: str, field: str):
    values = [r[field] for r in rows if r["condition"] == condition]
    if not values:
        return None
    arr = np.array(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "min": round(float(arr.min()), 3),
        "p10": round(float(np.percentile(arr, 10)), 3),
        "median": round(float(np.median(arr)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "max": round(float(arr.max()), 3),
    }


def _suggest(rows):
    out = {"distributions": {}, "suggested": {}}
    for field in ("laplacian_variance", "gradient_energy", "noise_sigma"):
        out["distributions"][field] = {
            condition: _distribution(rows, condition, field) for condition in CONDITIONS
        }

    for field, key in (("laplacian_variance", "laplacian_variance"),
                       ("gradient_energy", "gradient_energy")):
        original = out["distributions"][field]["original"]
        moderate = out["distributions"][field]["moderate_blur"]
        if not original or not moderate:
            continue
        out["suggested"][key] = {
            "poor_below": moderate["p90"],
            "good_above": original["p10"],
            "_basis": (
                "poor_below = 90th percentile of moderate-blur distribution; "
                "good_above = 10th percentile of original distribution"
            ),
        }

    noise = out["distributions"]["noise_sigma"]["original"]
    if noise:
        out["suggested"]["noise"] = {
            "acceptable_sigma": round(max(noise["p90"] * 1.5, 1.0), 2),
            "_basis": "1.5x the 90th percentile of noise sigma on clean reference images",
        }

    out["_disclaimer"] = (
        "Engineering calibration from synthetic degradation. Not clinical validation. "
        "Review the distributions before adopting any suggested anchor."
    )
    return out


if __name__ == "__main__":
    raise SystemExit(main())
