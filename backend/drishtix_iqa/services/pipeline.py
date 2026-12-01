"""
Combined quality-then-enhance pipeline.

This module is the integration surface for the rest of DrishtiX:

    result = quality_then_enhance(image_bytes=...)

    if result.status == "RECAPTURE_REQUIRED":
        # stop. Show reasons and guidance. No model is run.
        ...
    else:
        original = result.original_rgb    # feed to APTOS / IDRiD / DRIVE
        enhanced = result.enhanced_rgb    # visualisation and human review only

Responsibility boundary: this module owns quality and enhancement. It does not
import, call or know about APTOS, IDRiD, DRIVE, Grad-CAM or evidence fusion.
Those remain entirely the caller's concern.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from .config_loader import quality_config
from .image_enhancement_service import EnhancementResult, enhance_fundus
from .image_io import LoadedImage, load_image
from .image_quality_service import QualityResult, assess_fundus_quality


@dataclass
class PipelineResult:
    quality: QualityResult
    enhancement: Optional[EnhancementResult]
    processing_time_ms: float

    @property
    def status(self) -> str:
        return self.quality.status

    @property
    def downstream_ready(self) -> bool:
        return self.quality.downstream_ready

    @property
    def original_rgb(self) -> np.ndarray:
        """
        The unmodified original image.

        This is what APTOS, IDRiD and DRIVE must receive, each through its own
        existing training preprocessing.
        """
        return self.quality.image.rgb

    @property
    def enhanced_rgb(self) -> Optional[np.ndarray]:
        """Enhanced image for display and human review. Never for inference."""
        return self.enhancement.enhanced if self.enhancement else None

    @property
    def fov_mask(self) -> np.ndarray:
        """Working-resolution FOV mask, reusable by downstream visualisation."""
        return self.quality.fov.mask

    def to_dict(self) -> Dict[str, Any]:
        payload = self.quality.to_dict()
        payload["enhancement"] = self.enhancement.to_dict() if self.enhancement else None
        payload["processingTimeMs"] = round(self.processing_time_ms, 1)
        if self.enhancement is None:
            payload["enhancementSkipped"] = {
                "skipped": True,
                "reason": "Quality assessment returned RECAPTURE_REQUIRED; "
                          "enhancement was not attempted.",
            }
        return payload


def quality_then_enhance(
    image_bytes: Optional[bytes] = None,
    path: Optional[str] = None,
    source_name: Optional[str] = None,
    force_enhance: bool = False,
) -> PipelineResult:
    """
    Assess quality, then enhance only if the image is usable.

    Enhancement is skipped entirely on RECAPTURE_REQUIRED: there is no point
    spending the compute, and producing a polished-looking enhanced image from
    an unusable capture invites exactly the misreading this gate exists to
    prevent.

    `force_enhance` overrides the gate for debugging and demonstration only.
    """
    start = time.perf_counter()

    cfg = quality_config()
    wr = cfg["working_resolution"]
    loaded: LoadedImage = load_image(
        data=image_bytes,
        path=path,
        source_name=source_name,
        working_long_side=int(wr["long_side_px"]),
        working_min_long_side=int(wr["min_long_side_px"]),
    )

    quality = assess_fundus_quality(loaded=loaded)

    enhancement = None
    if quality.downstream_ready or force_enhance:
        enhancement = enhance_fundus(loaded, fov_mask=quality.fov.mask)

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return PipelineResult(
        quality=quality, enhancement=enhancement, processing_time_ms=elapsed_ms
    )
