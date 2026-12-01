"""
Centralised configuration access for the DrishtiX IQA + Enhancement module.

No threshold or weight may be hard-coded anywhere else in this module.
Every tunable value is read from config/quality_config.json or
config/enhancement_config.json through this loader.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict

_MODULE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CONFIG_DIR = os.environ.get(
    "DRISHTIX_IQA_CONFIG_DIR", os.path.join(_MODULE_ROOT, "config")
)

_QUALITY_FILE = "quality_config.json"
_ENHANCEMENT_FILE = "enhancement_config.json"

_cache: Dict[str, Dict[str, Any]] = {}
_lock = threading.Lock()


class ConfigError(RuntimeError):
    """Raised when a configuration file is missing, invalid or incomplete."""


def _load(filename: str) -> Dict[str, Any]:
    path = os.path.join(_CONFIG_DIR, filename)
    if not os.path.isfile(path):
        raise ConfigError(f"Configuration file not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Configuration file {filename} is not valid JSON: {exc}") from exc


def _get(filename: str) -> Dict[str, Any]:
    with _lock:
        if filename not in _cache:
            _cache[filename] = _load(filename)
        return _cache[filename]


def quality_config() -> Dict[str, Any]:
    """Return the quality engine configuration."""
    return _get(_QUALITY_FILE)


def enhancement_config() -> Dict[str, Any]:
    """Return the enhancement pipeline configuration."""
    return _get(_ENHANCEMENT_FILE)


def reload_configs() -> None:
    """Drop the cache. Used by tests and by any future settings UI."""
    with _lock:
        _cache.clear()


def config_dir() -> str:
    return _CONFIG_DIR


def config_versions() -> Dict[str, str]:
    """
    Version stamps for both config files.

    Every quality result carries these so that a stored screening can always be
    traced back to the exact thresholds that produced it.
    """
    return {
        "quality_config": quality_config().get("_meta", {}).get("version", "unknown"),
        "enhancement_config": enhancement_config().get("_meta", {}).get("version", "unknown"),
    }


def validate_configs() -> None:
    """
    Fail fast at startup rather than mid-request.

    Checks the invariants the scoring code relies on.
    """
    q = quality_config()
    e = enhancement_config()

    for key in ("working_resolution", "fov", "focus", "illumination",
                "retinal_visibility", "artifacts", "weights", "decision"):
        if key not in q:
            raise ConfigError(f"quality_config.json is missing required section '{key}'")

    weights = q["weights"]
    total = sum(v for k, v in weights.items() if not k.startswith("_"))
    if abs(total - 1.0) > 1e-6:
        raise ConfigError(
            f"quality_config.json weights must sum to 1.0, got {total:.6f}"
        )

    for section, name in (
        (q["fov"]["subscore_weights"], "fov.subscore_weights"),
        (q["focus"]["subscore_weights"], "focus.subscore_weights"),
        (q["illumination"]["subscore_weights"], "illumination.subscore_weights"),
        (q["retinal_visibility"]["subscore_weights"], "retinal_visibility.subscore_weights"),
    ):
        sub_total = sum(v for k, v in section.items() if not k.startswith("_"))
        if abs(sub_total - 1.0) > 1e-6:
            raise ConfigError(f"{name} must sum to 1.0, got {sub_total:.6f}")

    for key in ("clahe", "illumination_normalization", "denoising", "output"):
        if key not in e:
            raise ConfigError(f"enhancement_config.json is missing required section '{key}'")
