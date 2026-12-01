"""IDRiDSegmentationService.

Mirrors services/image_service.py + the DR classifier's role in
screening_service.py, but for the segmentation model. Kept as its own
service (not folded into screening_service's image handling) because
its preprocessing, output shape, and visualization needs are entirely
different from the classifier's.
"""
from __future__ import annotations

import numpy as np

from models.idrid_segmentation import (
    get_segmentation_model, CHANNELS, CHANNEL_LABELS, MODEL_NAME, MODEL_STATUS,
    DEFAULT_THRESHOLD, INPUT_SIZE, TEST_PERFORMANCE,
)
from utils.segmentation_preprocessing import load_and_preprocess_for_segmentation, InvalidImageError
from utils.mask_rendering import render_base_image, render_channel_overlay, render_combined_overlay


class SegmentationValidationError(Exception):
    pass


class IDRiDSegmentationService:
    def __init__(self):
        self.model = get_segmentation_model()

    def run(self, file_bytes: bytes, threshold: float = DEFAULT_THRESHOLD) -> dict:
        try:
            image_array, original_rgb = load_and_preprocess_for_segmentation(file_bytes)
        except InvalidImageError as e:
            return {"success": False, "error": str(e)}

        if not self.model.is_loaded:
            return {
                "success": False,
                "error": "Segmentation model is not available. "
                         f"({self.model.load_error or 'not loaded'})",
            }

        try:
            result = self.model.predict(image_array)
        except Exception as e:  # noqa: BLE001
            return {"success": False, "error": f"Segmentation inference failed: {e}"}

        canvas_pixels = INPUT_SIZE * INPUT_SIZE
        channel_results = {}
        for ch in CHANNELS:
            prob_map = result.probability_maps[ch]
            binary = prob_map >= threshold
            pixel_count = int(binary.sum())
            channel_results[ch] = {
                "label": CHANNEL_LABELS[ch],
                "pixelCount": pixel_count,
                "areaPercent": round(pixel_count / canvas_pixels * 100, 3),
                "meanProbability": round(float(prob_map.mean()), 4),
                "maxProbability": round(float(prob_map.max()), 4),
                "overlayImage": render_channel_overlay(original_rgb, prob_map, ch, threshold),
            }

        combined_image = render_combined_overlay(original_rgb, result.probability_maps, threshold)
        base_image = render_base_image(original_rgb)

        return {
            "success": True,
            "segmentation": {
                "model": MODEL_NAME,
                "status": MODEL_STATUS,
                "inputSize": [INPUT_SIZE, INPUT_SIZE],
                "threshold": threshold,
                "areaPercentNote": "Area percent is of the 768x768 model canvas, not physical retinal area.",
                "channels": channel_results,
                "baseImage": base_image,
                "combinedImage": combined_image,
                "testPerformance": TEST_PERFORMANCE,
            },
            "segmentationInferenceTimeMs": result.inference_time_ms,
        }
