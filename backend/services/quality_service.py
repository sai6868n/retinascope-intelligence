"""QualityService.

Wraps the standalone drishtix_iqa module (algorithmic image quality
assessment + enhancement — no trained model, deterministic CV) and adapts
its output to this backend's response conventions: base64 PNG data URIs
for images, camelCase JSON, the same shape family as
idrid_segmentation_service.py.

This is the gate the rest of the screening service sits behind:

    QUALITY CHECK
          |
          +---- RECAPTURE_REQUIRED --> stop. No model is run.
          |
          +---- PASS / REVIEW_RECOMMENDED
                     |
                     +--> ORIGINAL image --> APTOS / IDRiD (own preprocessing)
                     +--> ENHANCED image --> visualisation only

drishtix_iqa.services.pipeline.quality_then_enhance() already enforces this:
it skips enhancement entirely on RECAPTURE_REQUIRED, and its `original_rgb`
is always the untouched source array. This service does not re-implement
any of that decision logic — it only formats the result for the API and
never substitutes the enhanced image for the original anywhere.
"""
from __future__ import annotations

from PIL import Image

from drishtix_iqa.services.pipeline import quality_then_enhance
from utils.mask_rendering import render_base_image

DISPLAY_SIZE = (512, 512)


class QualityValidationError(Exception):
    pass


class QualityService:
    def run(self, file_bytes: bytes) -> dict:
        try:
            result = quality_then_enhance(image_bytes=file_bytes)
        except Exception as e:  # noqa: BLE001 — image_io raises its own typed
            # errors, but any unexpected failure here must not crash the
            # request; the caller (screening_service) treats this the same
            # way it treats a segmentation failure: additive, non-fatal.
            return {"success": False, "error": f"Quality assessment failed: {e}"}

        payload = result.to_dict()

        # Original is always available — it's what the caller feeds to
        # APTOS/IDRiD next regardless of the quality verdict.
        original_img = Image.fromarray(result.original_rgb)
        payload["originalImage"] = render_base_image(original_img)

        # Enhanced image only exists when enhancement actually ran
        # (skipped on RECAPTURE_REQUIRED unless force_enhance was set).
        if result.enhancement is not None:
            enhanced_img = Image.fromarray(result.enhanced_rgb)
            payload["enhancedImage"] = render_base_image(enhanced_img)
        else:
            payload["enhancedImage"] = None

        return {
            "success": True,
            "quality": payload,
            "downstreamReady": result.downstream_ready,
            "status": result.status,
        }
