"""
IQA + Enhancement API routes.

Three independent endpoints:

    POST /api/quality-check     quality assessment only
    POST /api/enhance           enhancement only
    POST /api/quality-enhance   gated combined pipeline

None of these touch the existing screening endpoint, and none of them invoke
APTOS, IDRiD, DRIVE or Grad-CAM. Mount this router alongside the existing
DrishtiX routers; nothing in the existing application needs to change.
"""

from __future__ import annotations

import cv2
from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse

from ..services import output_manager as om
from ..services.config_loader import enhancement_config
from ..services.debug_viz import build_enhancement_debug_image, build_quality_debug_image
from ..services.image_enhancement_service import STAGE_ORDER, enhance_fundus
from ..services.image_io import ImageLoadError, load_image
from ..services.image_quality_service import assess_fundus_quality
from ..services.pipeline import quality_then_enhance
from ._common import error_response, log_request, logger, read_upload

router = APIRouter(prefix="/api", tags=["Image Quality & Enhancement"])

_STAGE_KEYS = {
    "original": "original",
    "clahe": "clahe",
    "illumination_normalized": "illuminationNormalized",
    "denoised": "denoised",
    "enhanced": "enhanced",
}


def _save_enhancement_stages(result, request_id: str):
    cfg = enhancement_config()["output"]
    fmt = cfg.get("format", "png")
    jpeg_q = int(cfg.get("jpeg_quality", 95))
    saved = {}
    for stage in STAGE_ORDER:
        if stage not in result.stages:
            continue
        descriptor = om.save_rgb(
            result.stages[stage], "enhancement", request_id, stage, fmt=fmt, jpeg_quality=jpeg_q
        )
        saved[_STAGE_KEYS[stage]] = descriptor
    return saved


@router.post("/quality-check")
async def quality_check(
    file: UploadFile = File(...),
    debug: bool = Form(False),
):
    """Algorithmic fundus image quality assessment. No enhancement is performed."""
    request_id = om.new_request_id()
    try:
        data = await read_upload(file)
        result = assess_fundus_quality(image_bytes=data, source_name=file.filename)
        payload = result.to_dict()
        payload["success"] = True
        payload["requestId"] = request_id

        artifacts = {}
        artifacts["fovMask"] = om.save_mask(result.fov.mask, "quality", request_id, "fov_mask")
        if debug:
            debug_img = build_quality_debug_image(result)
            artifacts["debugPanel"] = om.save_rgb(
                debug_img, "quality", request_id, "quality_debug", fmt="png"
            )
        payload["artifacts"] = artifacts

        log_request(request_id, payload, "quality-check")
        return JSONResponse(content=payload)

    except ImageLoadError as exc:
        logger.warning("quality-check rejected request_id=%s code=%s", request_id, exc.code)
        return error_response(exc.code, exc.message)
    except Exception:
        logger.exception("quality-check failed request_id=%s", request_id)
        return error_response(
            "PROCESSING_ERROR",
            "An unexpected error occurred while assessing image quality.",
            status_code=500,
        )


@router.post("/enhance")
async def enhance(
    file: UploadFile = File(...),
    debug: bool = Form(False),
):
    """
    Enhancement only, without the quality gate.

    Exposed for development and for re-rendering an already-accepted image. In
    normal operation prefer /api/quality-enhance, which will not waste compute
    enhancing an image that has already failed the gate.
    """
    request_id = om.new_request_id()
    try:
        data = await read_upload(file)
        loaded = load_image(data=data, source_name=file.filename)

        # FOV is still needed so illumination normalisation does not estimate
        # its background over the black surround.
        quality = assess_fundus_quality(loaded=loaded)
        result = enhance_fundus(loaded, fov_mask=quality.fov.mask)

        saved = _save_enhancement_stages(result, request_id)
        payload = {
            "success": True,
            "requestId": request_id,
            "image": {
                "width": loaded.width,
                "height": loaded.height,
                "format": loaded.format,
            },
            **saved,
            "enhancementDetail": result.to_dict(),
            "processingTimeMs": round(result.processing_time_ms, 1),
        }

        if debug:
            strip = build_enhancement_debug_image(result.stages)
            if strip is not None:
                payload["debugStrip"] = om.save_rgb(
                    strip, "enhancement", request_id, "enhancement_debug", fmt="png"
                )

        logger.info(
            "endpoint=enhance request_id=%s dims=%sx%s ms=%.1f",
            request_id, loaded.width, loaded.height, result.processing_time_ms,
        )
        return JSONResponse(content=payload)

    except ImageLoadError as exc:
        logger.warning("enhance rejected request_id=%s code=%s", request_id, exc.code)
        return error_response(exc.code, exc.message)
    except Exception:
        logger.exception("enhance failed request_id=%s", request_id)
        return error_response(
            "PROCESSING_ERROR",
            "An unexpected error occurred while enhancing the image.",
            status_code=500,
        )


@router.post("/quality-enhance")
async def quality_enhance(
    file: UploadFile = File(...),
    debug: bool = Form(False),
):
    """
    Gated combined pipeline.

    On RECAPTURE_REQUIRED the response carries reasons and guidance,
    downstreamReady is false, and no enhancement is performed.
    """
    request_id = om.new_request_id()
    try:
        data = await read_upload(file)
        result = quality_then_enhance(image_bytes=data, source_name=file.filename)

        payload = result.to_dict()
        payload["success"] = True
        payload["requestId"] = request_id

        artifacts = {
            "fovMask": om.save_mask(result.quality.fov.mask, "quality", request_id, "fov_mask")
        }

        if result.enhancement is not None:
            saved = _save_enhancement_stages(result.enhancement, request_id)
            payload["enhancement"] = {
                **(payload.get("enhancement") or {}),
                **saved,
            }
            if debug:
                strip = build_enhancement_debug_image(result.enhancement.stages)
                if strip is not None:
                    artifacts["enhancementStrip"] = om.save_rgb(
                        strip, "enhancement", request_id, "enhancement_debug", fmt="png"
                    )

        if debug:
            artifacts["debugPanel"] = om.save_rgb(
                build_quality_debug_image(result.quality), "quality", request_id,
                "quality_debug", fmt="png",
            )

        payload["artifacts"] = artifacts

        log_request(request_id, payload, "quality-enhance")
        return JSONResponse(content=payload)

    except ImageLoadError as exc:
        logger.warning("quality-enhance rejected request_id=%s code=%s", request_id, exc.code)
        return error_response(exc.code, exc.message)
    except Exception:
        logger.exception("quality-enhance failed request_id=%s", request_id)
        return error_response(
            "PROCESSING_ERROR",
            "An unexpected error occurred while processing the image.",
            status_code=500,
        )


@router.get("/quality-config")
async def get_quality_config():
    """
    Expose the active thresholds and weights.

    Useful for the Settings screen and for making the score explainable in the
    UI: every displayed number can be shown next to the threshold it was
    compared against.
    """
    from ..services.config_loader import config_versions, enhancement_config as ec, quality_config
    return JSONResponse(content={
        "success": True,
        "versions": config_versions(),
        "quality": quality_config(),
        "enhancement": ec(),
    })
