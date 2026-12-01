#!/usr/bin/env python3
"""
Enhancement comparison.

Runs the enhancement pipeline over a set of images and records non-clinical
technical image metrics at every stage, so you can demonstrate that visibility
improved while fine structure was preserved.

    python -m drishtix_iqa.scripts.compare_enhancement \\
        --input-dir drishtix_iqa/sample_data \\
        --output enhancement_comparison.csv [--save-strips]

WHAT THIS DOES AND DOES NOT SHOW
--------------------------------
Shows:     contrast, entropy and edge energy before and after each stage, and
           whether edge energy stayed within the configured preservation band.
Does NOT show: any effect on diagnostic performance. The claim "enhancement
           improves DR detection" requires a controlled experiment comparing
           model outputs on original vs enhanced inputs against reference
           grades, which this script does not perform and which the current
           integration rule deliberately defers.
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

from drishtix_iqa.scripts.synthetic import degrade  # noqa: E402
from drishtix_iqa.services.debug_viz import build_enhancement_debug_image  # noqa: E402
from drishtix_iqa.services.image_enhancement_service import (  # noqa: E402
    STAGE_ORDER, enhance_fundus,
)
from drishtix_iqa.services.image_io import load_image  # noqa: E402
from drishtix_iqa.services.image_quality_service import assess_fundus_quality  # noqa: E402

FIELDS = [
    "image_id", "variant", "stage",
    "mean_intensity", "std_intensity", "contrast", "entropy", "edge_strength",
    "edge_ratio_vs_original", "processing_time_ms",
]

VARIANTS = ["original", "uneven_illumination", "low_contrast"]


def collect_images(input_dir: str):
    paths = []
    for pattern in ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"):
        paths.extend(sorted(glob(os.path.join(input_dir, pattern))))
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Enhancement stage comparison")
    parser.add_argument("--input-dir", default="drishtix_iqa/sample_data")
    parser.add_argument("--output", default="enhancement_comparison.csv")
    parser.add_argument("--save-strips", action="store_true")
    parser.add_argument("--strip-dir", default="enhancement_strips")
    args = parser.parse_args()

    paths = collect_images(args.input_dir)
    if not paths:
        print(f"No images found in {args.input_dir}", file=sys.stderr)
        return 1
    if args.save_strips:
        os.makedirs(args.strip_dir, exist_ok=True)

    rows = []
    for path in paths:
        image_id = os.path.splitext(os.path.basename(path))[0]
        base = load_image(path=path).rgb

        for variant in VARIANTS:
            variant_img = degrade(base, variant, rng_seed=7)
            ok, buffer = cv2.imencode(".png", cv2.cvtColor(variant_img, cv2.COLOR_RGB2BGR))
            if not ok:
                continue

            loaded = load_image(data=buffer.tobytes())
            quality = assess_fundus_quality(loaded=loaded)
            result = enhance_fundus(loaded, fov_mask=quality.fov.mask)

            original_edge = result.metrics["original"]["edgeStrength"]
            for stage in STAGE_ORDER:
                if stage not in result.metrics:
                    continue
                m = result.metrics[stage]
                rows.append({
                    "image_id": image_id,
                    "variant": variant,
                    "stage": stage,
                    "mean_intensity": round(m["meanIntensity"], 2),
                    "std_intensity": round(m["stdIntensity"], 2),
                    "contrast": round(m["contrast"], 2),
                    "entropy": round(m["entropy"], 3),
                    "edge_strength": round(m["edgeStrength"], 2),
                    "edge_ratio_vs_original": round(
                        m["edgeStrength"] / original_edge if original_edge > 1e-6 else 0.0, 3
                    ),
                    "processing_time_ms": round(result.processing_time_ms, 1),
                })

            if args.save_strips:
                strip = build_enhancement_debug_image(result.stages)
                if strip is not None:
                    cv2.imwrite(
                        os.path.join(args.strip_dir, f"{image_id}__{variant}.png"),
                        cv2.cvtColor(strip, cv2.COLOR_RGB2BGR),
                    )

            s = result.structure
            print(f"{image_id:26s} {variant:22s} "
                  f"edge_ratio={s.get('edgeRatio', 0):5.2f} "
                  f"{'ok' if s.get('withinExpectedRange') else 'FLAGGED'}")

    with open(args.output, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {args.output}")

    print("\nMean metric by variant and stage")
    print("-" * 78)
    print(f"{'variant':22s} {'stage':24s} {'contrast':>9s} {'entropy':>9s} {'edge':>9s}")
    for variant in VARIANTS:
        for stage in STAGE_ORDER:
            subset = [r for r in rows if r["variant"] == variant and r["stage"] == stage]
            if not subset:
                continue
            print(f"{variant:22s} {stage:24s} "
                  f"{np.mean([r['contrast'] for r in subset]):9.2f} "
                  f"{np.mean([r['entropy'] for r in subset]):9.3f} "
                  f"{np.mean([r['edge_strength'] for r in subset]):9.2f}")
    print("\nTechnical image metrics only. No diagnostic claim is implied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
