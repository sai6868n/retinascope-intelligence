"""GradCAMService.

Adapts models/gradcam.py's GradCAMGenerator (real gradient computation
against the loaded APTOS model) to this backend's response conventions —
base64 PNG data URIs, camelCase JSON, same shape family as
idrid_segmentation_service.py and quality_service.py.

Visualization parameters (overlay opacity, colormap, display size) come
from config/gradcam_config.json — configurable, not hardcoded, per the
project's convention — and only affect rendering, never the underlying
Grad-CAM computation itself.
"""
from __future__ import annotations

import json
import os

from PIL import Image

from models.gradcam import get_gradcam_generator
from utils.mask_rendering import render_gradcam_heatmap, render_gradcam_overlay

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "gradcam_config.json")

_DEFAULT_CONFIG = {
    "overlayAlpha": 0.45,
    "colormap": "JET",
    "displaySize": [448, 448],
}


def _load_config() -> dict:
    try:
        with open(CONFIG_PATH) as fh:
            cfg = json.load(fh)
        return {**_DEFAULT_CONFIG, **cfg}
    except Exception:  # noqa: BLE001 — visualization config is non-critical; fall back quietly
        return dict(_DEFAULT_CONFIG)


class GradCAMService:
    def __init__(self):
        self.generator = get_gradcam_generator()
        self._config = _load_config()

    def run(self, image_array, model, predicted_class: int, probabilities: dict) -> dict:
        result = self.generator.explain(image_array, model, predicted_class, probabilities)

        if not result.available:
            return {"available": False, "error": result.error}

        alpha = self._config["overlayAlpha"]
        colormap = self._config["colormap"]
        display_size = tuple(self._config["displaySize"])

        # Base image is reconstructed from the SAME array the model/Grad-CAM
        # actually saw (raw [0,255] float32, shape (1,224,224,3)) — not a
        # re-fetched copy of the original upload — so the overlay aligns
        # exactly with what drove the prediction.
        base_img = Image.fromarray(image_array[0].astype("uint8"), mode="RGB")

        return {
            "available": True,
            "targetClass": result.target_class,
            "targetLabel": result.target_label,
            "classProbability": result.class_probability,
            "heatmapImage": render_gradcam_heatmap(result.heatmap, colormap, display_size),
            "overlayImage": render_gradcam_overlay(base_img, result.heatmap, alpha, colormap, display_size),
            "heatmapStats": {
                "min": result.heatmap_min,
                "max": result.heatmap_max,
                "mean": result.heatmap_mean,
            },
            "config": {"overlayAlpha": alpha, "colormap": colormap},
            "method": "Grad-CAM (gradient-weighted class activation mapping) on the APTOS EfficientNetB0 classifier's final convolutional feature map.",
            "disclaimer": "Classifier attention visualization — highlights regions contributing to the predicted class. Not a lesion map, not a diagnosis.",
            "processingTimeMs": result.processing_time_ms,
        }
