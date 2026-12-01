"""VesselSegmentationService.

Mirrors IDRiDSegmentationService's structure, but for the single-channel
DRIVE vessel model. Kept as its own service (not folded into the IDRiD
one) because the two models have different input sizes (512 vs 768),
different preprocessing, and a single channel instead of five.

Per the model's own README.txt step 9 ("apply retinal FOV mask when
available"), this reuses the FOV detector already built for the quality
engine (drishtix_iqa.services.fov) rather than re-implementing FOV
detection a third time. This is read-only reuse of already-tested code;
if FOV detection fails for any reason, vessel segmentation still
returns its (unmasked) result rather than failing -- additive, never
blocking, same philosophy as every other stage in this pipeline.
"""
from __future__ import annotations

import numpy as np

from models.vessel_model import (
    get_vessel_model, MODEL_NAME, MODEL_STATUS, DEFAULT_THRESHOLD, INPUT_SIZE,
    VALIDATION_PERFORMANCE,
)
from utils.vessel_preprocessing import load_and_preprocess_for_vessels, InvalidImageError
from utils.mask_rendering import render_base_image, render_vessel_overlay


class VesselValidationError(Exception):
    pass


def _fov_mask_at(size: int, file_bytes: bytes):
    """Best-effort FOV mask resized to (size, size), or None if FOV
    detection isn't available/fails. Never raises."""
    try:
        from drishtix_iqa.services.image_io import load_image
        from drishtix_iqa.services.fov import detect_fov, resize_mask_to

        loaded = load_image(data=file_bytes)
        fov_result = detect_fov(loaded.working_rgb)
        return resize_mask_to(fov_result.mask, size, size)  # uint8 0/255
    except Exception:  # noqa: BLE001 -- FOV masking is a nice-to-have, not required
        return None


class VesselSegmentationService:
    def __init__(self):
        self.model = get_vessel_model()

    def run(self, file_bytes: bytes, threshold: float = DEFAULT_THRESHOLD) -> dict:
        try:
            image_array, original_rgb = load_and_preprocess_for_vessels(file_bytes)
        except InvalidImageError as e:
            return {"success": False, "error": str(e)}

        if not self.model.is_loaded:
            return {
                "success": False,
                "error": "Vessel segmentation model is not available. "
                         f"({self.model.load_error or 'not loaded'})",
            }

        try:
            result = self.model.predict(image_array)
        except Exception as e:  # noqa: BLE001
            return {"success": False, "error": f"Vessel segmentation inference failed: {e}"}

        prob_map = result.probability_map  # (512, 512)
        fov_mask = _fov_mask_at(INPUT_SIZE, file_bytes)  # uint8 0/255 or None
        fov_applied = fov_mask is not None

        binary = prob_map >= threshold
        if fov_applied:
            binary = binary & (fov_mask > 0)

        canvas_pixels = INPUT_SIZE * INPUT_SIZE
        fov_pixels = int((fov_mask > 0).sum()) if fov_applied else canvas_pixels
        pixel_count = int(binary.sum())

        return {
            "success": True,
            "vessels": {
                "model": MODEL_NAME,
                "status": MODEL_STATUS,
                "inputSize": [INPUT_SIZE, INPUT_SIZE],
                "threshold": threshold,
                "fovMaskApplied": fov_applied,
                "pixelCount": pixel_count,
                "areaPercentOfCanvas": round(pixel_count / canvas_pixels * 100, 3),
                "areaPercentOfFov": round(pixel_count / fov_pixels * 100, 3) if fov_pixels else None,
                "areaPercentNote": "Area percent is of the 512x512 model canvas (or of the detected FOV region when available), not physical retinal area or millimeters.",
                "meanProbability": round(float(prob_map.mean()), 4),
                "maxProbability": round(float(prob_map.max()), 4),
                "baseImage": render_base_image(original_rgb),
                "overlayImage": render_vessel_overlay(original_rgb, prob_map, threshold),
                "validationPerformance": VALIDATION_PERFORMANCE,
            },
            "vesselsInferenceTimeMs": result.inference_time_ms,
        }
