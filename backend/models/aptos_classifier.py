"""APTOS EfficientNetB0 DR classifier — the one REAL model currently
available. Loaded once as a singleton at app startup, not per-request.

This class's shape (predict(image_bytes) -> structured result) is the
same kind of adapter contract the rest of the future pipeline will use
(QualityAnalyzer.analyze(), VesselAnalyzer.analyze(), etc. in the other
stub files in this package) — so wiring in the next real model later
means writing a sibling class, not changing this one or the service
layer that calls it.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model_files", "best_stage2.keras")

CLASS_LABELS = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR",
}

REFERABLE_CLASSES = (2, 3, 4)
REFERRAL_THRESHOLD = 0.30  # validation-set operating point, NOT a clinical constant

MODEL_NAME = "APTOS EfficientNetB0"
MODEL_VERSION = "stage2-epoch5"
MODEL_STATUS = "research-prototype"

# Metrics from training_config.json / validation-set analysis — these describe
# the model's VALIDATION-SET operating point, never presented as this
# patient's individual result or as clinical deployment performance.
VALIDATION_ACCURACY = 0.7149
VALIDATION_MACRO_F1 = 0.5719
VALIDATION_SENSITIVITY = 0.9094
VALIDATION_SPECIFICITY = 0.8897


@dataclass
class DRPredictionResult:
    grade: int
    label: str
    probabilities: dict
    referable_probability: float
    referable: bool
    threshold: float
    inference_time_ms: float


class DRClassifier:
    """Singleton wrapper around the trained Keras model."""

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
            self._model = keras.models.load_model(MODEL_PATH)
        except Exception as e:  # noqa: BLE001 — surfaced via is_loaded()/load_error
            self._load_error = str(e)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self):
        return self._load_error

    def get_model(self):
        """Expose the SAME loaded model instance — for Grad-CAM, which must
        run against this exact model, not a second copy loaded from disk."""
        if not self.is_loaded:
            raise RuntimeError(f"Model is not loaded: {self._load_error or 'unknown error'}")
        return self._model

    def predict(self, image_array: np.ndarray) -> DRPredictionResult:
        """image_array: float32 array of shape (1, 224, 224, 3), raw [0,255]
        pixel values — see utils/preprocessing.py for why no further
        normalization happens here."""
        if not self.is_loaded:
            raise RuntimeError(f"Model is not loaded: {self._load_error or 'unknown error'}")

        t0 = time.perf_counter()
        probs = self._model.predict(image_array, verbose=0)[0]  # shape (5,), training=False path
        inference_ms = (time.perf_counter() - t0) * 1000

        probs = probs.astype(float)
        grade = int(np.argmax(probs))
        prob_dict = {str(i): round(float(p), 4) for i, p in enumerate(probs)}
        referable_prob = float(sum(probs[i] for i in REFERABLE_CLASSES))
        referable = referable_prob >= REFERRAL_THRESHOLD

        return DRPredictionResult(
            grade=grade,
            label=CLASS_LABELS[grade],
            probabilities=prob_dict,
            referable_probability=round(referable_prob, 4),
            referable=referable,
            threshold=REFERRAL_THRESHOLD,
            inference_time_ms=round(inference_ms, 1),
        )


_classifier_singleton: DRClassifier | None = None


def get_dr_classifier() -> DRClassifier:
    global _classifier_singleton
    if _classifier_singleton is None:
        _classifier_singleton = DRClassifier()
    return _classifier_singleton
