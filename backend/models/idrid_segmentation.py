"""IDRiD EfficientNetB0 U-Net segmentation model — the second REAL model.

Same singleton-at-startup pattern as models/aptos_classifier.py: loaded
once, kept in memory, never reloaded per-request. This model coexists
with the DR classifier — it does not replace it, and screening_service
calls both.

Channel order is fixed by the trained model and must not be reordered:
    0 = Microaneurysms   1 = Haemorrhages   2 = Hard Exudates
    3 = Soft Exudates    4 = Optic Disc
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model_files", "idrid_segmentation_model.keras")

CHANNELS = ["microaneurysms", "haemorrhages", "hardExudates", "softExudates", "opticDisc"]
CHANNEL_LABELS = {
    "microaneurysms": "Microaneurysms",
    "haemorrhages": "Haemorrhages",
    "hardExudates": "Hard Exudates",
    "softExudates": "Soft Exudates",
    "opticDisc": "Optic Disc",
}

MODEL_NAME = "IDRiD EfficientNetB0 U-Net"
MODEL_STATUS = "research-prototype"
DEFAULT_THRESHOLD = 0.50
INPUT_SIZE = 768

# Official held-out IDRiD test performance (segmentation_config.json /
# idrid_official_test_summary.csv) — documentation only. Never presented
# as this patient's result or as clinical validation.
TEST_PERFORMANCE = {
    "meanDice": 0.4874,
    "meanIoU": 0.3826,
    "perClassDice": {
        "microaneurysms": 0.4058,
        "haemorrhages": 0.3715,
        "hardExudates": 0.6188,
        "softExudates": 0.1033,
        "opticDisc": 0.9378,
    },
    "softExudatesNote": "Evaluated on 14/27 official test images (only 14 had annotations).",
}


@dataclass
class SegmentationResult:
    probability_maps: dict  # channel -> (768,768) float32 array, values in [0,1]
    inference_time_ms: float


class IDRiDSegmentationModel:
    """Singleton wrapper around the trained Keras U-Net."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
            cls._instance._load_error = None
        return cls._instance

    def load(self):
        """Load the model once. Call at FastAPI startup, not per-request."""
        if self._model is not None or self._load_error is not None:
            return
        try:
            from tensorflow import keras
            if not os.path.exists(MODEL_PATH):
                raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
            # compile=False per the supplied integration instructions — this
            # model is used for inference only, never retrained in-app.
            self._model = keras.models.load_model(MODEL_PATH, compile=False)
        except Exception as e:  # noqa: BLE001 — surfaced via is_loaded()/load_error
            self._load_error = str(e)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self):
        return self._load_error

    def predict(self, image_array: np.ndarray) -> SegmentationResult:
        """image_array: float32 array of shape (1, 768, 768, 3), scaled to
        [0,1] — see utils/segmentation_preprocessing.py. One forward pass
        produces all five channels; never call this per-channel."""
        if not self.is_loaded:
            raise RuntimeError(f"Model is not loaded: {self._load_error or 'unknown error'}")

        t0 = time.perf_counter()
        pred = self._model.predict(image_array, verbose=0)[0]  # (768, 768, 5)
        inference_ms = (time.perf_counter() - t0) * 1000

        probability_maps = {
            name: pred[:, :, i].astype(np.float32)
            for i, name in enumerate(CHANNELS)
        }
        return SegmentationResult(
            probability_maps=probability_maps,
            inference_time_ms=round(inference_ms, 1),
        )


_segmentation_singleton: IDRiDSegmentationModel | None = None


def get_segmentation_model() -> IDRiDSegmentationModel:
    global _segmentation_singleton
    if _segmentation_singleton is None:
        _segmentation_singleton = IDRiDSegmentationModel()
    return _segmentation_singleton
