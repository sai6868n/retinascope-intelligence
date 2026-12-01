"""The contract between the app and the report-writing LLM.

Training (training/generate_dataset.py) and serving (review_service, Step 6)
MUST build the model's input with the same code, or the model sees one format
while learning and another in production ("train/serve skew"). So the input
builder and the system prompt live here, once.

Lesson from the Step 5 evaluation: every numeric failure was a rounding tie
(0.8285 -> 82.8 or 82.9?). Python's answer depends on binary floating point,
which a language model cannot see. So code does ALL arithmetic and formatting
(the `display` block) and the model only copies.
"""
from __future__ import annotations

import json

SYSTEM_PROMPT = (
    "You are the report-writing component of a diabetic retinopathy (DR) screening tool. "
    "You receive a JSON fact packet and return ONE JSON object with exactly two keys: "
    "screeningSummary (a factual summary for the clinician) and patientExplanation (plain language for the patient). "
    "Rules: use only facts in the packet; copy every number exactly; values in the `display` block are already "
    "formatted, so copy them as written and never recompute or round; never add diagnoses, causes, treatments, "
    "medicines, doses, care-centre names or statistics that are not in the packet; pixel counts are segmentation "
    "pixels, not lesion counts; Grad-CAM is classifier attention, not lesion detection; if a section is marked "
    "missing, say it is unavailable; always state that ophthalmologist confirmation is required. Output JSON only."
)


def unwrap(x):
    """{"value": v, "source": ..., "type": ...} -> v. Provenance is for the audit
    log; the LLM doesn't need it and it would triple the prompt length."""
    if isinstance(x, dict):
        if {"value", "source", "type"} <= set(x):
            return x["value"]
        return {k: unwrap(v) for k, v in x.items()}
    return x


def build_display(flat: dict) -> dict:
    """Pre-formatted strings, using exactly the expression the template uses."""
    aptos = flat.get("aptos")
    d: dict = {}
    if not isinstance(aptos, dict) or "_missing" in aptos:
        return d
    probs = aptos.get("probabilities") or {}
    top = probs.get(str(aptos.get("predictedGrade")))
    if top is not None:
        d["topProbabilityPercent"] = f"{top * 100:.1f}"
    # Only what the model's two output fields actually say. The referral sentences are
    # written by code, so their percentages are not shown to the model.
    return d


def flatten_for_llm(fp: dict) -> dict:
    flat = {k: unwrap(v) for k, v in fp.items() if k != "guidance"}
    g = fp["guidance"]
    # Constant blocks (lifestyle, warning signs, care centres) are rendered by the app
    # straight from the knowledge base. Don't make the LLM re-type what it needn't say.
    flat["guidance"] = {k: g[k] for k in ("guidanceKey", "severityExplanation", "urgency", "whatToDoNext", "treatmentInfo")}
    flat["display"] = build_display(flat)
    return flat


def user_content(flat: dict) -> str:
    """Exact serialisation used in training AND serving (byte-for-byte)."""
    return json.dumps(flat, ensure_ascii=False, separators=(",", ":"))


def build_messages(flat: dict) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_content(flat)}]


def compose_patient_explanation(g: dict) -> str:
    """Deterministic patient text built only from curated guidance. It is the
    training target (v0), the fallback when the LLM is off or rejected, and the
    reference whose numbers the LLM output must keep."""
    parts = [g["severityExplanation"], "Recommended action: " + g["urgency"]["text"]]
    if g.get("treatmentInfo"):
        parts.append(g["treatmentInfo"])
    parts.append("Next steps: " + " ".join(g["whatToDoNext"]))
    parts.append("This is an AI-assisted screening result and needs confirmation by an ophthalmologist.")
    return " ".join(parts)
