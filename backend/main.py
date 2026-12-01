from __future__ import annotations

import logging

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from models.aptos_classifier import get_dr_classifier, MODEL_NAME
from models.idrid_segmentation import get_segmentation_model, MODEL_NAME as SEGMENTATION_MODEL_NAME
from models.vessel_model import get_vessel_model, MODEL_NAME as VESSEL_MODEL_NAME
from services.screening_service import ScreeningService
from services.review_service import ReviewService
from services.guidance_service import get_care_centres
from drishtix_iqa.services.config_loader import validate_configs as validate_quality_configs
from drishtix_iqa.services.config_loader import config_versions as quality_config_versions

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("retinascope")

app = FastAPI(title="RetinaScope AI — Real Model Integration")

# Dev CORS — restrict allow_origins in production via env var, not hard-coded.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_screening_service = ScreeningService()
_review_service = ReviewService()


@app.on_event("startup")
def load_model_on_startup():
    """Load both models ONCE at startup — never per-request."""
    # The quality/enhancement engine has no trained weights to load — it's
    # deterministic CV — but its config files ARE load-bearing (every
    # threshold and weight lives there), so validate them fail-fast rather
    # than discovering a missing/invalid config on the first upload.
    validate_quality_configs()
    logger.info("DrishtiX IQA configs validated: %s", quality_config_versions())

    classifier = get_dr_classifier()
    logger.info("Loading APTOS EfficientNetB0 model...")
    classifier.load()
    if classifier.is_loaded:
        logger.info("DR classifier loaded successfully.")
    else:
        logger.error("DR classifier failed to load: %s", classifier.load_error)

    segmentation_model = get_segmentation_model()
    logger.info("Loading IDRiD segmentation model...")
    segmentation_model.load()
    if segmentation_model.is_loaded:
        logger.info("IDRiD segmentation model loaded successfully.")
    else:
        logger.error("IDRiD segmentation model failed to load: %s", segmentation_model.load_error)

    vessel_model = get_vessel_model()
    logger.info("Loading DRIVE vessel segmentation model...")
    vessel_model.load()
    if vessel_model.is_loaded:
        logger.info("DRIVE vessel model loaded successfully.")
    else:
        logger.error("DRIVE vessel model failed to load: %s", vessel_model.load_error)


@app.get("/health")
async def health():
    classifier = get_dr_classifier()
    segmentation_model = get_segmentation_model()
    vessel_model = get_vessel_model()
    return {
        "status": "ok",
        "modelLoaded": classifier.is_loaded,
        "model": MODEL_NAME,
        "segmentationModelLoaded": segmentation_model.is_loaded,
        "segmentationModel": SEGMENTATION_MODEL_NAME,
        "vesselModelLoaded": vessel_model.is_loaded,
        "vesselModel": VESSEL_MODEL_NAME,
        "qualityEngine": "DrishtiX IQA (algorithmic, no trained model)",
        "qualityConfigVersions": quality_config_versions(),
    }


@app.post("/api/screen")
async def screen(file: UploadFile = File(...), segmentationThreshold: float = Form(0.50), vesselThreshold: float = Form(0.50)):
    if file is None:
        raise HTTPException(status_code=400, detail="No file uploaded.")

    try:
        file_bytes = await file.read()
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read uploaded file.")

    result = _screening_service.run(
        file_bytes, file.content_type,
        segmentation_threshold=segmentationThreshold,
        vessel_threshold=vesselThreshold,
    )

    if not result.get("success"):
        # Client-facing message only — no stack traces leaked.
        raise HTTPException(status_code=422, detail=result.get("error", "Screening failed."))

    return result


@app.get("/api/care-centres")
async def care_centres(state: str | None = None):
    """Care centres from the curated, human-verified list (no model involved)."""
    return get_care_centres(state)


@app.post("/api/review")
async def review(body: dict):
    """body: {"facts": <the exact JSON /api/screen already returned>}.

    Stateless by design (no report ID / no server-side storage yet — see
    README's Part 4 limitations): the frontend already holds the full
    screening result client-side, so it's simply POSTed back here. This
    never re-runs any model; it only builds the deterministic fact
    packet and (today) a deterministic narrative from numbers already
    computed by /api/screen. See services/review_service.py for the
    LLM integration seam.
    """
    facts = body.get("facts")
    if not facts:
        raise HTTPException(status_code=400, detail="Missing 'facts' — pass the /api/screen response body.")

    try:
        result = await run_in_threadpool(_review_service.generate, facts, body.get("state"))
    except Exception as e:  # noqa: BLE001 — never leak a stack trace to the client
        logger.exception("Review generation failed")
        raise HTTPException(status_code=500, detail=f"Review generation failed: {e}")

    return result
