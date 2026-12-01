from __future__ import annotations

from typing import Optional
from pydantic import BaseModel


class DRPredictionOut(BaseModel):
    grade: int
    label: str
    probabilities: dict[str, float]
    referableProbability: float
    referable: bool
    threshold: float


class ModelInfoOut(BaseModel):
    name: str
    version: str
    status: str


class PendingModule(BaseModel):
    status: str = "pending"
    message: str


class ScreenResponse(BaseModel):
    """Current real fields: prediction, model, inferenceTimeMs.
    Everything else in the eventual full contract (quality, enhancement,
    anatomy, lesions, gradcam, evidenceFusion, report) is intentionally
    absent right now rather than populated with placeholder values — see
    `pending` for what's not wired in yet and why."""
    success: bool
    prediction: DRPredictionOut
    model: ModelInfoOut
    inferenceTimeMs: float
    pending: dict[str, PendingModule]
    disclaimer: str = (
        "AI-assisted screening prototype — not a standalone medical "
        "diagnosis. Ophthalmologist confirmation is required."
    )


class ErrorResponse(BaseModel):
    success: bool = False
    error: str


class HealthResponse(BaseModel):
    status: str
    modelLoaded: bool
    model: str
