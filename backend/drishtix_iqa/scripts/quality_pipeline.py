#!/usr/bin/env python3
"""
Command-line entry point for the DrishtiX quality + enhancement module.

Usage:
    python -m drishtix_iqa.scripts.quality_pipeline --input fundus.jpg
    python -m drishtix_iqa.scripts.quality_pipeline --input fundus.jpg --outdir out --debug
    python -m drishtix_iqa.scripts.quality_pipeline --input fundus.jpg --json-only

Writes the quality JSON to stdout and, unless --json-only is given, saves the
FOV mask, every enhancement stage and the debug panel to --outdir.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from drishtix_iqa.services.config_loader import validate_configs  # noqa: E402
from drishtix_iqa.services.debug_viz import (  # noqa: E402
    build_enhancement_debug_image, build_quality_debug_image,
)
from drishtix_iqa.services.image_io import ImageLoadError  # noqa: E402
from drishtix_iqa.services.pipeline import quality_then_enhance  # noqa: E402

_STATUS_LINE = {
    "PASS": "PASS - suitable for AI screening",
    "REVIEW_RECOMMENDED": "REVIEW RECOMMENDED - proceeding with reduced confidence",
    "RECAPTURE_REQUIRED": "RECAPTURE REQUIRED - downstream analysis not attempted",
}


def _write(path, rgb):
    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Algorithmic fundus image quality assessment and enhancement"
    )
    parser.add_argument("--input", "-i", required=True, help="Path to a fundus image")
    parser.add_argument("--outdir", "-o", default="iqa_output")
    parser.add_argument("--debug", action="store_true", help="Write debug panels")
    parser.add_argument("--json-only", action="store_true", help="Print JSON, write nothing")
    parser.add_argument("--force-enhance", action="store_true",
                        help="Enhance even when the quality gate fails (debugging only)")
    args = parser.parse_args()

    try:
        validate_configs()
        result = quality_then_enhance(path=args.input, force_enhance=args.force_enhance)
    except ImageLoadError as exc:
        print(json.dumps({"success": False,
                          "error": {"code": exc.code, "message": exc.message}}, indent=2))
        return 2

    payload = result.to_dict()
    payload["success"] = True

    if args.json_only:
        print(json.dumps(payload, indent=2))
        return 0

    os.makedirs(args.outdir, exist_ok=True)
    written = []

    written.append(_write(os.path.join(args.outdir, "fov_mask.png"),
                          cv2.cvtColor(result.quality.fov.mask, cv2.COLOR_GRAY2RGB)))

    if result.enhancement is not None:
        for stage, image in result.enhancement.stages.items():
            written.append(_write(os.path.join(args.outdir, f"{stage}.png"), image))

    if args.debug:
        written.append(_write(os.path.join(args.outdir, "quality_debug.png"),
                              build_quality_debug_image(result.quality)))
        if result.enhancement is not None:
            strip = build_enhancement_debug_image(result.enhancement.stages)
            if strip is not None:
                written.append(_write(os.path.join(args.outdir, "enhancement_debug.png"), strip))

    json_path = os.path.join(args.outdir, "quality_result.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    written.append(json_path)

    q = result.quality
    print(f"\n{'=' * 66}")
    print("  DrishtiX AI  -  Algorithmic Fundus Image Quality Assessment")
    print(f"{'=' * 66}")
    print(f"  Image             {q.image.width} x {q.image.height}  {q.image.format}")
    print(f"  Overall score     {q.overall_score:.1f} / 100")
    print(f"  Decision          {_STATUS_LINE[q.status]}")
    print(f"{'-' * 66}")
    print(f"  Focus             {q.focus.score:6.1f}  {q.focus.status:5s}  "
          f"lap={q.focus.laplacian_variance:.1f} grad={q.focus.gradient_energy:.1f} "
          f"noise={q.focus.noise_sigma:.2f}")
    print(f"  Illumination      {q.illumination.score:6.1f}  {q.illumination.status:5s}  "
          f"mean={q.illumination.mean_intensity:.1f} range={q.illumination.dynamic_range:.1f} "
          f"uniformity={q.illumination.uniformity:.2f}")
    print(f"  Field of view     {q.fov.score:6.1f}  {q.fov.status:5s}  "
          f"coverage={q.fov.coverage_percent:.1f}% completeness={q.fov.completeness:.2f}")
    print(f"  Visibility        {q.visibility.score:6.1f}  {q.visibility.status:5s}  "
          f"entropy={q.visibility.entropy:.2f} local_contrast={q.visibility.local_contrast:.1f}")
    print(f"{'-' * 66}")

    for reason in q.decision.reasons:
        print(f"  - {reason}")
    if q.decision.guidance:
        print("\n  Recapture guidance:")
        for line in q.decision.guidance:
            print(f"  > {line}")
    for warning in q.artifacts.warnings:
        print(f"  ! {warning}")

    if result.enhancement is not None:
        s = result.enhancement.structure
        print(f"{'-' * 66}")
        print(f"  Enhancement       {result.enhancement.processing_time_ms:.0f} ms")
        if s.get("enabled"):
            print(f"  Edge ratio        {s['edgeRatio']:.2f}  "
                  f"({'within' if s['withinExpectedRange'] else 'OUTSIDE'} expected range)")
            if s.get("flag"):
                print(f"  ! {s['flag']}")
    else:
        print(f"{'-' * 66}")
        print("  Enhancement       skipped (quality gate not passed)")

    print(f"{'-' * 66}")
    print(f"  Total time        {result.processing_time_ms:.0f} ms")
    print(f"  Downstream ready  {result.downstream_ready}")
    print(f"{'=' * 66}")
    print("  Technical image-quality assessment only. Not clinically validated.")
    print("  Ophthalmologist confirmation required.\n")
    print(f"  Wrote {len(written)} files to {args.outdir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
