"""Deterministic evidence engine -- Source 6 in the fact hierarchy.

Turns a raw /api/screen response (already-computed model outputs) into
a structured, provenance-tagged FACT_PACKET. This module NEVER calls a
model and NEVER calls an LLM -- it is pure, deterministic transformation
of numbers the backend already computed elsewhere. Nothing here can
change a DR grade, a referral decision, a pixel count, or a quality
score; it only reorganizes and labels them.

Every fact carries:
  - source: which model/engine actually produced it (for audit)
  - type: MODEL_FACT | COMPUTED_FACT | RULE_BASED_DECISION |
    VISUALIZATION | MISSING_DATA

Two referral views are computed and kept separate on purpose (see
grade-based vs probability-based below) -- the two are never silently
merged into one flag.
"""
from __future__ import annotations

from models.aptos_classifier import REFERABLE_CLASSES  # noqa: F401 (documents the >=2 rule's source)

REVIEW_PRIORITY_RECAPTURE = "RECAPTURE"
REVIEW_PRIORITY_HIGH = "HIGH"
REVIEW_PRIORITY_STANDARD = "STANDARD"


def _fact(value, source: str, fact_type: str):
    return {"value": value, "source": source, "type": fact_type}


def build_fact_packet(screening_result: dict) -> dict:
    """screening_result: the exact dict returned by ScreeningService.run()
    (equivalently, the JSON body of a /api/screen response). Returns a
    FACT_PACKET -- never raises; missing sections become MISSING_DATA
    facts rather than KeyErrors, since Review/Report must still render
    something useful for a partially-failed screening."""

    packet = {"quality": None, "aptos": None, "idrid": None, "drive": None, "gradcam": None}

    # --- Quality (Source 4) -------------------------------------------------
    quality = screening_result.get("quality")
    if quality and quality.get("quality"):
        q = quality["quality"]
        dims = q.get("dimensionScores", {})
        packet["quality"] = {
            "overallScore": _fact(q.get("overallScore"), "QualityEngine", "MODEL_FACT"),
            "status": _fact(q.get("status"), "QualityEngine", "MODEL_FACT"),
            "focusScore": _fact(dims.get("focus"), "QualityEngine", "MODEL_FACT"),
            "illuminationScore": _fact(dims.get("illumination"), "QualityEngine", "MODEL_FACT"),
            "fovScore": _fact(dims.get("fov"), "QualityEngine", "MODEL_FACT"),
            "retinalVisibilityScore": _fact(dims.get("retinal_visibility"), "QualityEngine", "MODEL_FACT"),
            "recaptureRequired": _fact(quality.get("recapture", {}).get("required", False), "QualityEngine", "RULE_BASED_DECISION"),
        }
    else:
        packet["quality"] = {"_missing": _fact(True, "QualityEngine", "MISSING_DATA")}

    # --- APTOS (Source 1) ----------------------------------------------------
    prediction = screening_result.get("prediction")
    if prediction:
        grade = prediction.get("grade")
        threshold = prediction.get("threshold")
        grade_based_referable = grade is not None and grade >= 2
        probability_based_referable = prediction.get("referable")  # already computed in models/aptos_classifier.py
        packet["aptos"] = {
            "model": _fact(screening_result.get("model", {}).get("name"), "APTOS", "MODEL_FACT"),
            "predictedGrade": _fact(grade, "APTOS", "MODEL_FACT"),
            "predictedLabel": _fact(prediction.get("label"), "APTOS", "MODEL_FACT"),
            "probabilities": _fact(prediction.get("probabilities"), "APTOS", "MODEL_FACT"),
            "referableProbability": _fact(prediction.get("referableProbability"), "APTOS", "COMPUTED_FACT"),
            "probabilityThreshold": _fact(threshold, "APTOS", "MODEL_FACT"),
            "gradeBasedReferable": _fact(grade_based_referable, "APTOS", "RULE_BASED_DECISION"),
            "probabilityBasedReferable": _fact(probability_based_referable, "APTOS", "RULE_BASED_DECISION"),
            "referralViewsAgree": _fact(grade_based_referable == probability_based_referable, "DeterministicEvidenceEngine", "COMPUTED_FACT"),
        }
    else:
        packet["aptos"] = {"_missing": _fact(True, "APTOS", "MISSING_DATA")}

    # --- IDRiD (Source 2) -----------------------------------------------------
    segmentation = screening_result.get("segmentation")
    if segmentation and segmentation.get("channels"):
        ch = segmentation["channels"]
        packet["idrid"] = {
            name: {
                "pixelCount": _fact(ch[name].get("pixelCount"), "IDRiD", "MODEL_FACT"),
                "areaPercent": _fact(ch[name].get("areaPercent"), "IDRiD", "COMPUTED_FACT"),
            }
            for name in ("microaneurysms", "haemorrhages", "hardExudates", "softExudates")
            if name in ch
        }
        packet["idrid"]["opticDisc"] = {
            "detected": _fact(ch.get("opticDisc", {}).get("pixelCount", 0) > 0, "IDRiD", "MODEL_FACT"),
        }
    else:
        packet["idrid"] = {"_missing": _fact(True, "IDRiD", "MISSING_DATA")}

    # --- DRIVE (Source 3) ------------------------------------------------------
    vessels = screening_result.get("vessels")
    if vessels:
        density = vessels.get("areaPercentOfFov") if vessels.get("fovMaskApplied") else vessels.get("areaPercentOfCanvas")
        packet["drive"] = {
            "vesselDensityPercent": _fact(density, "DRIVE", "COMPUTED_FACT"),
            "fovMaskApplied": _fact(vessels.get("fovMaskApplied"), "DRIVE", "MODEL_FACT"),
            "pixelCount": _fact(vessels.get("pixelCount"), "DRIVE", "MODEL_FACT"),
        }
    else:
        packet["drive"] = {"_missing": _fact(True, "DRIVE", "MISSING_DATA")}

    # --- Grad-CAM (Source 5) ----------------------------------------------------
    gradcam = screening_result.get("gradcam")
    if gradcam and gradcam.get("available"):
        packet["gradcam"] = {
            "available": _fact(True, "GradCAM", "MODEL_FACT"),
            "targetClass": _fact(gradcam.get("targetClass"), "GradCAM", "MODEL_FACT"),
            "targetLabel": _fact(gradcam.get("targetLabel"), "GradCAM", "MODEL_FACT"),
            "classProbability": _fact(gradcam.get("classProbability"), "GradCAM", "MODEL_FACT"),
        }
    else:
        packet["gradcam"] = {
            "available": _fact(False, "GradCAM", "MISSING_DATA"),
            "error": _fact((gradcam or {}).get("error"), "GradCAM", "MISSING_DATA"),
        }

    # --- Deterministic Evidence Engine (Source 6): review priority -------------
    packet["reviewPriority"] = _fact(_compute_review_priority(screening_result), "DeterministicEvidenceEngine", "RULE_BASED_DECISION")

    return packet


def _compute_review_priority(screening_result: dict) -> str:
    """Rules, in order -- never delegated to the LLM (spec section 26)."""
    quality = screening_result.get("quality")
    if quality and quality.get("recapture", {}).get("required"):
        return REVIEW_PRIORITY_RECAPTURE

    prediction = screening_result.get("prediction")
    if not prediction:
        return REVIEW_PRIORITY_STANDARD

    grade = prediction.get("grade")
    if grade is not None and grade >= 2:
        return REVIEW_PRIORITY_HIGH

    grade_based = grade is not None and grade >= 2
    probability_based = prediction.get("referable")
    if grade_based != probability_based:
        return REVIEW_PRIORITY_HIGH

    return REVIEW_PRIORITY_STANDARD
