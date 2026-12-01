"""DRIVE EfficientNetB0 U-Net vessel segmentation model -- the third REAL
model in the pipeline.

Same singleton-at-startup pattern as models/aptos_classifier.py and
models/idrid_segmentation.py: loaded once, kept in memory, never
reloaded per-request. Coexists with, does not replace, the other two.

Architecture verified by unzipping drive_vessel_model.keras (a Keras v3
archive) and reading its own config.json directly -- not assumed:
  fundus_image (512,512,3)
    -> [flattened EfficientNetB0 encoder + 4-stage U-Net decoder with
       skip connections -- 276 layers total, not nested as a single
       sub-model the way APTOS's backbone was]
    -> vessel_probability (Conv2D(1, 1x1, activation="sigmoid"))
Single-channel output: vessel probability map, 512x512x1.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model_files", "drive_vessel_model.keras")

MODEL_NAME = "DRIVE EfficientNetB0 U-Net"
MODEL_STATUS = "research-prototype"
DEFAULT_THRESHOLD = 0.50
INPUT_SIZE = 512

# Validation-set performance (model_files/vessel_config.json /
# stage2_validation_results.csv) -- documentation only, never presented
# as this patient's result or as independent clinical validation. NOTE:
# this is VALIDATION performance, not official-test performance -- the
# official DRIVE test set's ground-truth vessel masks were not available
# locally (see README.txt), so no test-set accuracy metric exists.
VALIDATION_PERFORMANCE = {
    "dice": 0.7790,
    "iou": 0.6381,
    "sensitivity": 0.7554,
    "specificity": 0.9734,
    "precision": 0.8080,
    "note": "Validation-set metrics. Official DRIVE test set has no locally available ground truth, so official test accuracy was not computed -- only inference (20/20 images) was run against it.",
}


@dataclass
class VesselResult:
    probability_map: np.ndarray  # (512, 512) float32, values in [0,1]
    inference_time_ms: float


class DriveVesselModel:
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
            # compile=False per the model's own README.txt -- inference only,
            # never retrained in-app.
            self._model = keras.models.load_model(MODEL_PATH, compile=False)
        except Exception as e:  # noqa: BLE001 -- surfaced via is_loaded()/load_error
            self._load_error = str(e)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self):
        return self._load_error

    def predict(self, image_array: np.ndarray) -> VesselResult:
        """image_array: float32 array of shape (1, 512, 512, 3), RAW
        [0,255] values -- see utils/vessel_preprocessing.py. This model
        rescales internally; do not pre-divide by 255."""
        if not self.is_loaded:
            raise RuntimeError(f"Model is not loaded: {self._load_error or 'unknown error'}")

        t0 = time.perf_counter()
        pred = self._model.predict(image_array, verbose=0)[0]  # (512, 512, 1)
        inference_ms = (time.perf_counter() - t0) * 1000

        return VesselResult(
            probability_map=pred[:, :, 0].astype(np.float32),
            inference_time_ms=round(inference_ms, 1),
        )


_vessel_singleton: DriveVesselModel | None = None


def get_vessel_model() -> DriveVesselModel:
    global _vessel_singleton
    if _vessel_singleton is None:
        _vessel_singleton = DriveVesselModel()
    return _vessel_singleton
