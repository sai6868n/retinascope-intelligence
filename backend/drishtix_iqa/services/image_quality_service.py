"""
Algorithmic fundus image quality assessment.

This is NOT a trained clinical image-quality classifier and must never be
described as one. It is a deterministic computer-vision pipeline whose every
output traces to a defined calculation and a configured threshold.

Public contract:

    result = assess_fundus_quality(image_bytes=..., path=...)
    result.status           -> "PASS" | "REVIEW_RECOMMENDED" | "RECAPTURE_REQUIRED"
    result.overall_score    -> 0-100
    result.to_dict()        -> API-shaped response fragment
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from .artifacts import ArtifactResult, assess_artifacts
from .config_loader import config_versions, quality_config
from .decision import DecisionResult, decide
from .focus import FocusResult, assess_focus
from .fov import FOVResult, detect_fov
from .illumination import IlluminationResult, assess_illumination
from .image_io import LoadedImage, load_image
from .scoring import weighted_score
from .visibility import VisibilityResult, assess_visibility

ENGINE_NAME = "Algorithmic fundus image quality assessment"
ENGINE_VERSION = "1.0.0"


@dataclass
class QualityResult:
    image: LoadedImage
    fov: FOVResult
    focus: FocusResult
    illumination: IlluminationResult
    visibility: VisibilityResult
    artifacts: ArtifactResult
    decision: DecisionResult
    overall_score: float
    processing_time_ms: float
    dimension_scores: Dict[str, float] = field(default_factory=dict)

    @property
    def status(self) -> str:
        return self.decision.status

    @property
    def downstream_ready(self) -> bool:
        return self.decision.downstream_ready

    def to_dict(self) -> Dict[str, Any]:
        return {
            "engine": {
                "name": ENGINE_NAME,
                "version": ENGINE_VERSION,
                "method": "deterministic computer vision (no learned model)",
                "configVersions": config_versions(),
                "disclaimer": (
                    "Technical image-quality assessment for AI-assisted screening. "
                    "Thresholds are initial engineering values and are not clinically validated."
                ),
            },
            "image": {
                "width": self.image.width,
                "height": self.image.height,
                "channels": self.image.channels,
                "format": self.image.format,
                "workingScale": round(self.image.working_scale, 4),
            },
            "quality": {
                "overallScore": round(self.overall_score, 1),
                "status": self.status,
                "dimensionScores": {k: round(v, 1) for k, v in self.dimension_scores.items()},
                "weights": {
                    k: v for k, v in quality_config()["weights"].items()
                    if not k.startswith("_")
                },
                "focus": self.focus.to_dict(),
                "illumination": self.illumination.to_dict(),
                "fov": self.fov.to_dict(),
                "retinalVisibility": self.visibility.to_dict(),
                "artifacts": self.artifacts.to_dict(),
            },
            "recapture": self.decision.to_dict(),
            "downstreamReady": self.downstream_ready,
            "processingTimeMs": round(self.processing_time_ms, 1),
        }


def assess_fundus_quality(
    image_bytes: Optional[bytes] = None,
    path: Optional[str] = None,
    source_name: Optional[str] = None,
    loaded: Optional[LoadedImage] = None,
) -> QualityResult:
    """
    Run the full quality assessment.

    Accepts raw bytes, a path, or an already-loaded image (so the combined
    pipeline can decode once and reuse). Raises ImageLoadError on bad input.
    """
    start = time.perf_counter()
    cfg = quality_config()

    if loaded is None:
        wr = cfg["working_resolution"]
        loaded = load_image(
            data=image_bytes,
            path=path,
            source_name=source_name,
            working_long_side=int(wr["long_side_px"]),
            working_min_long_side=int(wr["min_long_side_px"]),
        )

    working = loaded.working_rgb

    fov_result = detect_fov(working, cfg)
    eroded = fov_result.eroded_mask

    focus_result = assess_focus(working, eroded, cfg)
    illum_result = assess_illumination(working, eroded, cfg)
    vis_result = assess_visibility(working, eroded, cfg)
    art_result = assess_artifacts(working, eroded, cfg)

    dimension_scores = {
        "focus": focus_result.score,
        "illumination": illum_result.score,
        "fov": fov_result.score,
        "retinal_visibility": vis_result.score,
    }
    overall = weighted_score(dimension_scores, cfg["weights"])

    metrics = {
        "fov": {
            "coverage_percent": fov_result.coverage_percent,
            "completeness": fov_result.completeness,
            "detected": fov_result.detected,
        },
        "illumination": {
            "mean_intensity": illum_result.mean_intensity,
            "dark_pixel_percent": illum_result.dark_pixel_percent,
            "bright_pixel_percent": illum_result.bright_pixel_percent,
            "uniformity": illum_result.uniformity,
        },
        "focus": {
            "noise_sigma": focus_result.noise_sigma,
        },
        "visibility": {
            "valid_pixel_percent": vis_result.valid_pixel_percent,
        },
    }

    decision_result = decide(dimension_scores, overall, metrics, cfg)

    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return QualityResult(
        image=loaded,
        fov=fov_result,
        focus=focus_result,
        illumination=illum_result,
        visibility=vis_result,
        artifacts=art_result,
        decision=decision_result,
        overall_score=float(overall),
        processing_time_ms=elapsed_ms,
        dimension_scores=dimension_scores,
    )
