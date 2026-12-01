#!/usr/bin/env python3
"""
Engineering stress test for the quality engine.

Takes a set of reference fundus images, applies ten controlled degradations to
each, runs the quality engine on all of them, and writes a CSV.

This is an ENGINEERING STRESS TEST, not clinical validation. It checks that the
engine responds in the expected direction and magnitude to known image faults.
It says nothing about agreement with a human grader.

Usage:
    python -m drishtix_iqa.scripts.stress_test_quality \\
        --input-dir drishtix_iqa/sample_data \\
        --output quality_stress_test.csv [--save-images]

Point --input-dir at a small sample of real fundus images from a locally
available dataset (APTOS / IDRiD / DRIVE) before setting final thresholds. The
synthetic images in sample_data are only a stand-in so the pipeline can run
with no dataset present.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from glob import glob

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from drishtix_iqa.scripts.synthetic import DEGRADATIONS, degrade  # noqa: E402
from drishtix_iqa.services.image_quality_service import assess_fundus_quality  # noqa: E402
from drishtix_iqa.services.image_io import load_image  # noqa: E402

FIELDS = [
    "image_id", "condition",
    "overall_score", "focus_score", "illumination_score",
    "fov_score", "retinal_visibility_score",
    "status", "failure_reasons",
    "laplacian_variance", "gradient_energy",
    "mean_intensity", "dynamic_range", "uniformity",
    "fov_coverage_percent", "fov_completeness",
    "entropy", "local_contrast", "edge_strength",
    "processing_time_ms",
]


def collect_images(input_dir: str):
    patterns = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff")
    paths = []
    for pattern in patterns:
        paths.extend(sorted(glob(os.path.join(input_dir, pattern))))
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Quality engine stress test")
    parser.add_argument("--input-dir", default="drishtix_iqa/sample_data")
    parser.add_argument("--output", default="quality_stress_test.csv")
    parser.add_argument("--save-images", action="store_true",
                        help="Write the degraded images alongside the CSV.")
    parser.add_argument("--image-dir", default="stress_images")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    paths = collect_images(args.input_dir)
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        print(f"No images found in {args.input_dir}", file=sys.stderr)
        return 1

    if args.save_images:
        os.makedirs(args.image_dir, exist_ok=True)

    rows = []
    for path in paths:
        image_id = os.path.splitext(os.path.basename(path))[0]
        base = load_image(path=path).rgb

        for condition in DEGRADATIONS:
            degraded = degrade(base, condition, rng_seed=7)

            if args.save_images:
                cv2.imwrite(
                    os.path.join(args.image_dir, f"{image_id}__{condition}.png"),
                    cv2.cvtColor(degraded, cv2.COLOR_RGB2BGR),
                )

            ok, buffer = cv2.imencode(".png", cv2.cvtColor(degraded, cv2.COLOR_RGB2BGR))
            if not ok:
                continue
            result = assess_fundus_quality(image_bytes=buffer.tobytes())

            rows.append({
                "image_id": image_id,
                "condition": condition,
                "overall_score": round(result.overall_score, 2),
                "focus_score": round(result.focus.score, 2),
                "illumination_score": round(result.illumination.score, 2),
                "fov_score": round(result.fov.score, 2),
                "retinal_visibility_score": round(result.visibility.score, 2),
                "status": result.status,
                "failure_reasons": " | ".join(result.decision.reasons),
                "laplacian_variance": round(result.focus.laplacian_variance, 2),
                "gradient_energy": round(result.focus.gradient_energy, 2),
                "mean_intensity": round(result.illumination.mean_intensity, 2),
                "dynamic_range": round(result.illumination.dynamic_range, 2),
                "uniformity": round(result.illumination.uniformity, 3),
                "fov_coverage_percent": round(result.fov.coverage_percent, 2),
                "fov_completeness": round(result.fov.completeness, 3),
                "entropy": round(result.visibility.entropy, 3),
                "local_contrast": round(result.visibility.local_contrast, 2),
                "edge_strength": round(result.visibility.edge_strength, 2),
                "processing_time_ms": round(result.processing_time_ms, 1),
            })
            print(f"{image_id:28s} {condition:20s} "
                  f"overall={result.overall_score:6.2f} {result.status}")

    with open(args.output, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} rows to {args.output}")
    _summary(rows)
    return 0


def _summary(rows) -> None:
    print("\nMean overall score by condition")
    print("-" * 64)
    for condition in DEGRADATIONS:
        subset = [r for r in rows if r["condition"] == condition]
        if not subset:
            continue
        mean = float(np.mean([r["overall_score"] for r in subset]))
        statuses = {}
        for r in subset:
            statuses[r["status"]] = statuses.get(r["status"], 0) + 1
        breakdown = ", ".join(f"{k}={v}" for k, v in sorted(statuses.items()))
        print(f"{condition:22s} {mean:6.2f}   {breakdown}")


if __name__ == "__main__":
    raise SystemExit(main())
