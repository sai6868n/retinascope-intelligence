from __future__ import annotations

from utils.preprocessing import load_and_preprocess, InvalidImageError

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/jpg", "image/webp"}
MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB


class ImageValidationError(Exception):
    pass


def validate_and_preprocess(file_bytes: bytes, content_type: str | None):
    if not file_bytes:
        raise ImageValidationError("Uploaded file is empty.")
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise ImageValidationError("File is too large (max 15 MB).")
    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
        # Don't hard-reject on content_type alone (browsers/clients vary) —
        # but bytes must still decode as a real image below.
        pass
    try:
        return load_and_preprocess(file_bytes)
    except InvalidImageError as e:
        raise ImageValidationError(str(e)) from e
