"""
Shared request handling for the IQA routes.

Keeps upload validation, error shaping and logging in one place so the three
endpoints stay thin. Internal exception detail is logged server-side and never
returned to the client.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict

from fastapi import HTTPException, UploadFile
from fastapi.responses import JSONResponse

from ..services.image_io import ImageLoadError

logger = logging.getLogger("drishtix.iqa")

MAX_UPLOAD_BYTES = int(os.environ.get("DRISHTIX_IQA_MAX_UPLOAD_MB", "25")) * 1024 * 1024

ALLOWED_CONTENT_TYPES = {
    "image/jpeg", "image/jpg", "image/png",
    "image/tiff", "image/bmp", "image/webp",
    "application/octet-stream",  # some clients send this for TIFF
}


def error_response(code: str, message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "error": {"code": code, "message": message}},
    )


async def read_upload(file: UploadFile) -> bytes:
    """
    Read an uploaded file with a hard size ceiling.

    The declared content type is checked as a cheap first filter only; the
    actual decision about whether the bytes are a usable image is made by the
    decoder in image_io, which does not trust the client at all.
    """
    if file is None:
        raise HTTPException(status_code=400, detail="No file was uploaded.")

    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise ImageLoadError(
            "UNSUPPORTED_FORMAT",
            f"Content type '{file.content_type}' is not accepted. Upload a JPG, PNG or TIFF image.",
        )

    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise ImageLoadError(
            "FILE_TOO_LARGE",
            f"Uploaded file exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )
    return data


def log_request(request_id: str, payload: Dict[str, Any], endpoint: str) -> None:
    """
    Server-side request log.

    Deliberately records only technical image properties and timings. No patient
    identifier, no filename, no image content.
    """
    image = payload.get("image", {})
    quality = payload.get("quality", {})
    logger.info(
        "endpoint=%s request_id=%s dims=%sx%s status=%s overall=%s ms=%s",
        endpoint,
        request_id,
        image.get("width"),
        image.get("height"),
        quality.get("status"),
        quality.get("overallScore"),
        payload.get("processingTimeMs"),
    )
