"""ReviewService -- Review + Report synthesis.

FACTS FIRST. LLM SECOND. This module's deterministic path (fact packet
-> template narrative -> validated response) works completely on its
own, with no external API call, and IS the required fallback per the
project's own spec ("the application must still produce a useful
Review/Report if the LLM API is unavailable... this fallback must be
generated directly from structured facts, no hallucination").

The LLM (services/llm_client.py, OFF by default) may write ONLY two fields,
screeningSummary and patientExplanation. It is used only when the facts are
complete (llm_eligible), and its output is shown only if it passes every check
in services/llm_validation.py. Otherwise the template below is used, so a
wrong or missing model output can never reach the screen. The other report
fields (key findings, evidence, referral, limitations) are always from code.

No API keys live in this file or anywhere in the frontend.
"""
from __future__ import annotations

from services.fact_packet import build_fact_packet, REVIEW_PRIORITY_RECAPTURE
import time

from services.guidance_service import build_guidance
from services.llm_client import get_llm_client
from services.llm_contract import build_messages, compose_patient_explanation, flatten_for_llm
from services.llm_validation import validate_llm_output


def _v(fact):
    """Unwrap a {"value": ..., "source": ..., "type": ...} fact dict."""
    return fact["value"] if isinstance(fact, dict) and "value" in fact else fact


def llm_eligible(fp: dict) -> tuple[bool, str | None]:
    """The model was trained and tested only on complete cases. When quality is
    missing or failed, or there is no DR classification, it improvised (it wrote a
    false quality failure in testing), so those cases always use the template."""
    quality, aptos = fp.get("quality", {}), fp.get("aptos", {})
    if "_missing" in quality:
        return False, "quality assessment missing"
    if _v(quality.get("recaptureRequired")):
        return False, "recapture required"
    if "_missing" in aptos or _v(aptos.get("predictedGrade")) is None:
        return False, "DR classification missing"
    return True, None


def _deterministic_narrative(fp: dict) -> dict:
    """Builds the exact structured shape the spec requires, entirely from
    fact_packet values -- the same shape a real LLM call must also
    produce, so the validator and the frontend never need to know which
    path generated a given review."""
    aptos = fp.get("aptos", {})
    idrid = fp.get("idrid", {})
    drive = fp.get("drive", {})
    gradcam = fp.get("gradcam", {})
    quality = fp.get("quality", {})

    quality_missing = "_missing" in quality and bool(_v(quality["_missing"]))
    # Quality assessment missing is only a dead end if there is also no DR result. If the
    # classifier ran, its result must still be reported (the old code discarded it).
    if quality_missing and "_missing" in aptos:
        return {
            "screeningSummary": "Image quality assessment is unavailable for this screening. No downstream evidence was generated.",
            "keyFindings": ["Quality evidence unavailable."],
            "modelEvidence": {"drClassification": "Unavailable.", "lesionEvidence": "Unavailable.", "vesselEvidence": "Unavailable.", "attentionEvidence": "Unavailable."},
            "referralExplanation": "Referral cannot be assessed without a completed screening.",
            "limitations": ["Quality evidence unavailable — screening incomplete."],
        }

    if _v(quality.get("recaptureRequired")):
        return {
            "screeningSummary": "The uploaded image did not meet the configured quality threshold for AI-assisted screening. Recapture is required before DR classification or segmentation evidence can be generated.",
            "keyFindings": ["Image quality gate: recapture required.", "No DR classification, lesion evidence, vessel evidence, or classifier attention visualization was generated for this image."],
            "modelEvidence": {"drClassification": "Not run — image did not pass the quality gate.", "lesionEvidence": "Not run.", "vesselEvidence": "Not run.", "attentionEvidence": "Not run."},
            "referralExplanation": "Referral assessment requires a quality-passing image and was not performed.",
            "limitations": ["AI-assisted screening only.", "Ophthalmologist confirmation is required.", "Current engineering quality thresholds are not clinically validated."],
        }

    # --- DR classification narrative -----------------------------------
    if "_missing" in aptos:
        dr_sentence = "DR classification evidence is unavailable for this screening."
        grade_label = None
        key_findings = ["DR classification evidence unavailable."]
        referral_sentence = "Referral cannot be assessed without DR classification evidence."
    else:
        grade = _v(aptos["predictedGrade"])
        label = _v(aptos["predictedLabel"])
        grade_label = f"Level {grade} — {label}"
        top_prob = _v(aptos["probabilities"]).get(str(grade)) if _v(aptos["probabilities"]) else None
        dr_sentence = (
            f"The APTOS classifier predicts {grade_label}"
            + (f", with the highest model probability ({top_prob*100:.1f}%) assigned to this class." if top_prob is not None else ".")
        )
        grade_based = _v(aptos["gradeBasedReferable"])
        prob_based = _v(aptos["probabilityBasedReferable"])
        agree = _v(aptos["referralViewsAgree"])
        ref_prob = _v(aptos["referableProbability"])
        threshold = _v(aptos["probabilityThreshold"])
        if agree:
            referral_sentence = (
                f"Both referral views agree: grade-based (Level ≥ 2) and probability-based "
                f"(referable probability {ref_prob*100:.1f}% against the configured {threshold*100:.0f}% threshold) "
                f"both indicate the image is {'REFERABLE' if grade_based else 'NON-REFERABLE'} under the configured screening rule."
            )
        else:
            referral_sentence = (
                "Referral criteria differ between the grade-based and probability-based operating rules "
                f"(grade-based: {'REFERABLE' if grade_based else 'NON-REFERABLE'}; "
                f"probability-based: {'REFERABLE' if prob_based else 'NON-REFERABLE'}, "
                f"at {ref_prob*100:.1f}% against a {threshold*100:.0f}% threshold). Human review is recommended."
            )
        key_findings = [dr_sentence, referral_sentence]

    # --- Lesion narrative -------------------------------------------------
    if "_missing" in idrid:
        lesion_sentence = "Lesion/anatomy segmentation evidence is unavailable for this screening."
    else:
        parts = []
        for name, label in (("microaneurysms", "microaneurysm"), ("haemorrhages", "haemorrhage"), ("hardExudates", "hard exudate"), ("softExudates", "soft exudate")):
            if name in idrid:
                px = _v(idrid[name]["pixelCount"])
                pct = _v(idrid[name]["areaPercent"])
                parts.append(f"predicted {label} segmentation covering {px:,} pixels ({pct}% of the evaluated model canvas)")
        disc = "the optic disc was detected" if _v(idrid.get("opticDisc", {}).get("detected")) else "the optic disc was not detected"
        lesion_sentence = "The IDRiD segmentation model produced " + "; ".join(parts) + f"; {disc}." if parts else f"The IDRiD segmentation model ran; {disc}."
        key_findings.append(lesion_sentence)

    # --- Vessel narrative ---------------------------------------------------
    if "_missing" in drive:
        vessel_sentence = "Vessel segmentation evidence is unavailable for this screening."
    else:
        density = _v(drive["vesselDensityPercent"])
        fov_note = "of the detected retinal field-of-view" if _v(drive["fovMaskApplied"]) else "of the model evaluation canvas"
        vessel_sentence = f"DRIVE produced a predicted vessel segmentation covering approximately {density}% {fov_note}."
        key_findings.append(vessel_sentence)

    # --- Grad-CAM narrative --------------------------------------------------
    if _v(gradcam.get("available")):
        target_label = _v(gradcam["targetLabel"])
        attention_sentence = f"Grad-CAM is available as a classifier attention visualization, showing regions that contributed more strongly to the APTOS {target_label} prediction. This is an explanation of the classifier's output, not lesion detection."
    else:
        attention_sentence = "AI attention visualization (Grad-CAM) is unavailable for this image; the DR prediction above is unaffected."

    summary = " ".join([dr_sentence, lesion_sentence if "_missing" not in idrid else "", vessel_sentence if "_missing" not in drive else "", attention_sentence])
    if quality_missing:
        summary += " Image quality assessment was unavailable for this screening."
        key_findings.append("Image quality assessment unavailable.")
    summary += " These outputs are AI-assisted screening evidence and require ophthalmologist confirmation."

    return {
        "screeningSummary": summary.strip(),
        "keyFindings": key_findings,
        "modelEvidence": {
            "drClassification": dr_sentence,
            "lesionEvidence": lesion_sentence,
            "vesselEvidence": vessel_sentence,
            "attentionEvidence": attention_sentence,
        },
        "referralExplanation": referral_sentence,
        "limitations": [
            "AI-assisted screening only — not a standalone medical diagnosis.",
            "Model probabilities are not clinically calibrated confidence.",
            "Segmentation pixel counts are not lesion counts.",
            "Grad-CAM is classifier attention, not lesion detection.",
            "Current engineering quality thresholds are not clinically validated.",
            "Ophthalmologist confirmation is required.",
        ],
    }


def _validate_narrative(narrative: dict, fp: dict) -> bool:
    """Minimal fact-grounding checks (spec section 23). The deterministic
    path is generated FROM the facts so it always passes; this exists as
    the seam a real LLM response would also have to pass before being
    shown to the user."""
    required_keys = {"screeningSummary", "keyFindings", "modelEvidence", "referralExplanation", "limitations"}
    if not required_keys.issubset(narrative.keys()):
        return False
    aptos = fp.get("aptos", {})
    if "_missing" not in aptos:
        grade = _v(aptos["predictedGrade"])
        label = _v(aptos["predictedLabel"])
        # The narrative must not contradict the model's own grade/label.
        if grade is not None and f"Level {grade}" not in narrative.get("modelEvidence", {}).get("drClassification", ""):
            return False
        if label and label not in narrative.get("modelEvidence", {}).get("drClassification", ""):
            return False
    return True


class ReviewService:
    def __init__(self, llm_client=None):
        # llm_client=None -> read RETINASCOPE_LLM from the environment (default: off).
        self._llm = llm_client if llm_client is not None else get_llm_client()

    def generate(self, screening_result: dict, state: str | None = None) -> dict:
        fact_packet = build_fact_packet(screening_result)
        # Curated guidance is chosen from facts, never by the LLM.
        fact_packet["guidance"] = build_guidance(fact_packet, state=state)

        # The template is always built: it is the fallback AND the reference the LLM must match.
        narrative = _deterministic_narrative(fact_packet)
        template_fields = {"screeningSummary": narrative["screeningSummary"],
                           "patientExplanation": compose_patient_explanation(fact_packet["guidance"])}
        narrative["patientExplanation"] = template_fields["patientExplanation"]
        method = "deterministic-template"
        llm = {"enabled": self._llm is not None, "attempted": False, "used": False,
               "fallbackReason": "LLM disabled" if self._llm is None else None, "problems": [], "elapsedMs": None}

        if self._llm is not None:
            eligible, why = llm_eligible(fact_packet)
            if not eligible:
                llm["fallbackReason"] = f"not eligible: {why}"
            else:
                llm["attempted"] = True
                flat, t0 = flatten_for_llm(fact_packet), time.perf_counter()
                try:
                    parsed, problems = validate_llm_output(self._llm.generate(build_messages(flat)), flat, template_fields)
                except Exception as e:  # noqa: BLE001 -- any LLM failure must degrade to the template
                    parsed, problems = None, [f"LLM error: {type(e).__name__}"]
                llm["elapsedMs"] = round((time.perf_counter() - t0) * 1000)
                if parsed is not None:
                    narrative["screeningSummary"] = parsed["screeningSummary"]
                    narrative["patientExplanation"] = parsed["patientExplanation"]
                    method, llm["used"] = "llm-validated", True
                else:
                    llm["fallbackReason"], llm["problems"] = "LLM output failed validation", problems[:5]

        validated = _validate_narrative(narrative, fact_packet)

        return {
            "success": True,
            "review": {
                "summary": narrative["screeningSummary"],
                "patientExplanation": narrative["patientExplanation"],
                "keyFindings": narrative["keyFindings"],
                "evidenceNarrative": narrative["modelEvidence"],
                "referralExplanation": narrative["referralExplanation"],
                "limitations": narrative["limitations"],
                "reviewPriority": _v(fact_packet["reviewPriority"]),
                "patientGuidance": fact_packet["guidance"],
            },
            "factPacket": fact_packet,
            "grounding": {
                "validated": validated,
                "method": method,
                "llm": llm,
                "note": "Summary and patient explanation: deterministic template." if method == "deterministic-template"
                        else "Summary and patient explanation: LLM-written, checked against the facts.",
            },
        }
