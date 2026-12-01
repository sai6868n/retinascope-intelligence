"""
Standalone development server for the DrishtiX IQA + Enhancement module.

This exists so the module can be exercised in isolation through Swagger before
it is wired into the real DrishtiX backend. It is NOT the production entry
point.

Run:
    uvicorn drishtix_iqa.app:app --reload --port 8100

Then open http://localhost:8100/docs and upload a fundus image.

To integrate into the existing DrishtiX FastAPI application instead, add two
lines to that application and change nothing else:

    from drishtix_iqa.routes.quality import router as iqa_router
    app.include_router(iqa_router)

and mount the outputs directory with whatever static mechanism the host
application already uses.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .routes.quality import router as iqa_router
from .services import output_manager as om
from .services.config_loader import config_versions, validate_configs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

app = FastAPI(
    title="DrishtiX AI - Image Quality & Enhancement Engine",
    description=(
        "Algorithmic fundus image quality assessment and enhancement.\n\n"
        "Deterministic computer vision; no learned quality model. "
        "Thresholds are initial engineering values and are not clinically validated. "
        "This is an AI-assisted screening component. Ophthalmologist confirmation "
        "is required for any clinical decision."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # development only; restrict before deployment
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

app.include_router(iqa_router)


@app.on_event("startup")
def _startup() -> None:
    validate_configs()
    om.ensure_output_dirs()
    removed = om.cleanup_old_outputs(max_age_hours=24.0)
    logging.getLogger("drishtix.iqa").info(
        "IQA module ready. configs=%s pruned_output_dirs=%d", config_versions(), removed
    )


app.mount("/outputs", StaticFiles(directory=om.OUTPUT_ROOT), name="outputs")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "module": "drishtix-iqa",
        "version": "1.0.0",
        "configVersions": config_versions(),
    }
