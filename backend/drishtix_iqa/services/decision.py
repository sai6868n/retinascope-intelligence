"""
Quality decision layer.

Turns four dimension scores plus their raw metrics into one of three outcomes,
together with human-readable reasons and actionable recapture guidance.

Design rules, in order of importance:

  1. A single slightly sub-ideal metric never rejects an image. Rejection
     requires either a critical failure on one dimension or an accumulation of
     borderline flags.
  2. Every reason names the specific problem. "Quality score too low" is not an
     acceptable output - the operator cannot act on it.
  3. Guidance is generic capture advice. No device-specific instruction is ever
     emitted, because the capture device is unknown to this module.
  4. The rules are explicit and readable rather than learned, so the decision
     can be audited and shown to a reviewer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from .config_loader import quality_config

PASS = "PASS"
REVIEW = "REVIEW_RECOMMENDED"
RECAPTURE = "RECAPTURE_REQUIRED"


@dataclass
class DecisionResult:
    status: str
    reasons: List[str] = field(default_factory=list)
    critical_issues: List[str] = field(default_factory=list)
    review_flags: List[str] = field(default_factory=list)
    guidance: List[str] = field(default_factory=list)
    downstream_ready: bool = True

    @property
    def recapture_required(self) -> bool:
        return self.status == RECAPTURE

    def to_dict(self) -> Dict[str, Any]:
        return {
            "required": self.recapture_required,
            "reasons": self.reasons,
            "guidance": self.guidance,
            "criticalIssues": self.critical_issues,
            "reviewFlags": self.review_flags,
        }


# Guidance is keyed by issue so the same problem never produces two different
# phrasings, and so the UI can localise by key rather than by string matching.
_GUIDANCE = {
    "focus": "Hold the camera steady, allow autofocus to settle, and recapture.",
    "illumination_dark": "Increase illumination or reduce the working distance, then recapture.",
    "illumination_bright": "Reduce flash intensity or exposure, then recapture.",
    "illumination_uneven": "Re-align the camera with the pupil centre so the retina is lit evenly, then recapture.",
    "fov_coverage": "Move closer to the pupil and centre the retinal field before recapturing.",
    "fov_truncated": "Re-centre the field so the full retinal disc is inside the frame, then recapture.",
    "noise": "Increase illumination so the camera can use a lower sensor gain, then recapture.",
    "visibility": "Ask the patient to blink, check for lens fogging or obstruction, then recapture.",
    "anatomy": "Frame the image so the optic disc and macular region are both visible.",
    "general": "Recapture the image with the patient steady and the camera aligned to the pupil.",
}


def decide(scores: Dict[str, float], overall: float, metrics: Dict[str, Any],
           config: Dict[str, Any] = None) -> DecisionResult:
    """
    Apply the rule-based decision layer.

    `scores` holds the four 0-100 dimension scores; `metrics` holds the raw
    measured values needed for the critical checks (which are deliberately
    driven by raw quantities, not by scores, so that a badly tuned weight
    cannot mask a genuinely unusable image).
    """
    full_cfg = config or quality_config()
    cfg = full_cfg["decision"]

    critical: List[str] = []
    review: List[str] = []
    reasons: List[str] = []
    guidance_keys: List[str] = []

    # --- critical checks -------------------------------------------------
    if scores["focus"] < full_cfg["focus"]["critical_below"]:
        critical.append("SEVERE_BLUR")
        reasons.append(
            "Image appears insufficiently focused; fine retinal structures are not resolvable."
        )
        guidance_keys.append("focus")

    coverage = metrics["fov"]["coverage_percent"]
    completeness = metrics["fov"]["completeness"]
    if coverage < cfg["fov_critical_coverage_percent"]:
        critical.append("INSUFFICIENT_FOV")
        reasons.append(
            f"Retinal field-of-view is too limited; only {coverage:.1f}% of the frame "
            "contains retinal content."
        )
        guidance_keys.append("fov_coverage")
    elif completeness < cfg["fov_critical_completeness"]:
        critical.append("TRUNCATED_FOV")
        reasons.append(
            "The retinal field appears substantially cropped or truncated at the frame edge."
        )
        guidance_keys.append("fov_truncated")

    mean_intensity = metrics["illumination"]["mean_intensity"]
    if mean_intensity < cfg["illumination_critical_mean_low"]:
        critical.append("SEVERE_UNDEREXPOSURE")
        reasons.append("Illumination is too low; the retina is severely underexposed.")
        guidance_keys.append("illumination_dark")
    elif mean_intensity > cfg["illumination_critical_mean_high"]:
        critical.append("SEVERE_OVEREXPOSURE")
        reasons.append("Image contains excessive overexposure; retinal detail is washed out.")
        guidance_keys.append("illumination_bright")

    if metrics["illumination"]["dark_pixel_percent"] > cfg["illumination_critical_dark_percent"]:
        critical.append("EXCESSIVE_DARK_AREA")
        reasons.append(
            f"{metrics['illumination']['dark_pixel_percent']:.0f}% of the retinal area is "
            "too dark to assess."
        )
        guidance_keys.append("illumination_dark")

    if metrics["illumination"]["bright_pixel_percent"] > cfg["illumination_critical_bright_percent"]:
        critical.append("EXCESSIVE_CLIPPING")
        reasons.append(
            f"{metrics['illumination']['bright_pixel_percent']:.0f}% of the retinal area is "
            "blown out to white."
        )
        guidance_keys.append("illumination_bright")

    noise_cfg = full_cfg["focus"].get("noise", {})
    noise_sigma = metrics.get("focus", {}).get("noise_sigma", 0.0)
    if noise_sigma > float(noise_cfg.get("severe_sigma", 22.0)):
        critical.append("EXCESSIVE_NOISE")
        reasons.append(
            f"Image noise is severe (estimated sigma {noise_sigma:.1f}); apparent sharpness "
            "is dominated by noise rather than retinal detail."
        )
        guidance_keys.append("noise")

    if scores["retinal_visibility"] < full_cfg["retinal_visibility"]["critical_below"]:
        critical.append("POOR_VISIBILITY")
        reasons.append(
            "Retinal visibility is insufficient; contrast and structural detail are too low "
            "for reliable assessment."
        )
        guidance_keys.append("visibility")

    # --- borderline flags ------------------------------------------------
    focus_bands = full_cfg["focus"]["status_bands"]
    if full_cfg["focus"]["critical_below"] <= scores["focus"] < focus_bands["fair_at_or_above"]:
        review.append("MARGINAL_FOCUS")
        reasons.append("Focus is marginal; small lesions may be difficult to resolve.")
        guidance_keys.append("focus")

    illum_bands = full_cfg["illumination"]["status_bands"]
    if full_cfg["illumination"]["critical_below"] <= scores["illumination"] < illum_bands["fair_at_or_above"]:
        review.append("MARGINAL_ILLUMINATION")
        reasons.append("Illumination is marginal across the retinal field.")

    if float(noise_cfg.get("acceptable_sigma", 4.0)) < noise_sigma <= float(
            noise_cfg.get("severe_sigma", 22.0)):
        review.append("ELEVATED_NOISE")
        reasons.append(
            f"Image noise is elevated (estimated sigma {noise_sigma:.1f}); fine detail "
            "may be obscured."
        )
        guidance_keys.append("noise")

    if metrics["illumination"]["uniformity"] < 0.5:
        review.append("UNEVEN_ILLUMINATION")
        reasons.append("Illumination is strongly uneven across the retinal field.")
        guidance_keys.append("illumination_uneven")

    vis_bands = full_cfg["retinal_visibility"]["status_bands"]
    if full_cfg["retinal_visibility"]["critical_below"] <= scores["retinal_visibility"] < vis_bands["fair_at_or_above"]:
        review.append("MARGINAL_VISIBILITY")
        reasons.append("Retinal visibility is marginal; assessment confidence may be reduced.")

    if scores["fov"] < 45.0 and "INSUFFICIENT_FOV" not in critical and "TRUNCATED_FOV" not in critical:
        review.append("MARGINAL_FOV")
        reasons.append("Retinal field coverage is smaller than ideal for screening.")
        guidance_keys.append("fov_coverage")

    # --- resolve status --------------------------------------------------
    if critical:
        status = RECAPTURE
    elif overall < cfg["critical_overall_below"]:
        status = RECAPTURE
        critical.append("OVERALL_QUALITY_CRITICAL")
        reasons.append(
            "Combined image quality is below the minimum required for automated screening."
        )
        guidance_keys.append("general")
    elif len(review) >= int(cfg["max_review_flags_before_recapture"]):
        status = RECAPTURE
        reasons.append(
            "Several quality dimensions are simultaneously marginal; recapture is recommended "
            "rather than proceeding."
        )
        guidance_keys.append("general")
    elif review or overall < cfg["pass_overall_at_or_above"]:
        status = REVIEW
        if not reasons:
            reasons.append(
                "Image quality is acceptable but below the confident-pass band; "
                "human review is recommended."
            )
    else:
        status = PASS

    if status == PASS and not reasons:
        reasons.append("All quality dimensions are within the acceptable range.")

    seen = set()
    guidance = []
    for key in guidance_keys:
        if key not in seen:
            seen.add(key)
            guidance.append(_GUIDANCE[key])

    if status == RECAPTURE and not guidance:
        guidance.append(_GUIDANCE["general"])
    if status != RECAPTURE:
        guidance = []

    # REVIEW_RECOMMENDED still proceeds downstream. The reduced confidence is
    # carried forward in the result so the screening report can surface it,
    # rather than being silently dropped here.
    downstream_ready = status != RECAPTURE

    return DecisionResult(
        status=status,
        reasons=_dedupe(reasons),
        critical_issues=_dedupe(critical),
        review_flags=_dedupe(review),
        guidance=guidance,
        downstream_ready=downstream_ready,
    )


def _dedupe(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out
