"""Curated guidance layer -- Source 7 in the fact hierarchy.

Selects vetted guidance (severity explanation, urgency, next steps,
lifestyle advice, warning signs, care centres) from the JSON files in
backend/knowledge/ based ONLY on facts already in the fact packet.
It never calls a model or an LLM and never generates medical text:
every sentence it returns was written and reviewed by a human.

Why this exists: medical advice and care-centre details must not come
from an LLM's memory. The LLM (later) may reword this guidance, but the
content and the choice of what applies to a case are decided here.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

_KB_DIR = Path(__file__).resolve().parent.parent / "knowledge"


def _load(name: str) -> dict:
    # Loaded once at import: a missing or invalid file fails at startup,
    # not on the first patient screening.
    with open(_KB_DIR / name, encoding="utf-8") as f:
        return json.load(f)


_GUIDANCE = _load("dr_guidance.json")
_CENTRES = _load("eye_centres.json")


def _v(fact):
    return fact["value"] if isinstance(fact, dict) and "value" in fact else fact


def _show_unverified() -> bool:
    """Demo/testing switch. Production should leave this unset so only verified centres appear."""
    return os.environ.get("RETINASCOPE_SHOW_UNVERIFIED_CENTRES", "").strip() == "1"


def _select_centres(state: str | None, include_unverified: bool, limit: int = 3) -> list[dict]:
    candidates = [c for c in _CENTRES["centres"] if c["verified"] or include_unverified]
    if state:
        same = [c for c in candidates if c["state"].lower() == state.lower()]
        rest = [c for c in candidates if c not in same]
        candidates = same + rest
    return [
        {k: c[k] for k in ("id", "name", "city", "state", "level", "website", "verified")}
        for c in candidates[:limit]
    ]


def required_phrases(guidance_key: str) -> list[str]:
    """Regexes a patient explanation must match so the model cannot soften the urgency."""
    entry = _GUIDANCE["grades"].get(str(guidance_key)) or _GUIDANCE["special"].get(str(guidance_key)) or {}
    return entry.get("mustMention", [])


def get_care_centres(state: str | None = None, include_unverified: bool | None = None, limit: int = 3) -> dict:
    include = _show_unverified() if include_unverified is None else include_unverified
    centres = _select_centres(state, include, limit)
    return {"centres": centres, "note": None if centres else "No verified care centres are configured yet."}


def build_guidance(fact_packet: dict, state: str | None = None, include_unverified_centres: bool | None = None) -> dict:
    """Never raises. Returns a provenance-tagged guidance block."""
    quality = fact_packet.get("quality") or {}
    aptos = fact_packet.get("aptos") or {}

    if _v(quality.get("recaptureRequired")):
        key, entry, referable, agree = "recapture", _GUIDANCE["special"]["recapture"], False, True
    elif "_missing" in aptos or _v(aptos.get("predictedGrade")) is None:
        key, entry, referable, agree = "unavailable", _GUIDANCE["special"]["unavailable"], False, True
    else:
        grade = str(_v(aptos["predictedGrade"]))
        entry = _GUIDANCE["grades"].get(grade)
        if entry is None:
            key, entry, referable, agree = "unavailable", _GUIDANCE["special"]["unavailable"], False, True
        else:
            key = grade
            referable = bool(_v(aptos.get("gradeBasedReferable")) or _v(aptos.get("probabilityBasedReferable")))
            agree = bool(_v(aptos.get("referralViewsAgree")))

    next_steps = list(entry["whatToDoNext"])
    if not agree:
        next_steps.append("The automated referral rules disagree for this image, so have it reviewed by an eye care professional.")

    include = _show_unverified() if include_unverified_centres is None else include_unverified_centres
    centres = _select_centres(state, include, 3) if referable else []

    return {
        "source": "KnowledgeBase",
        "type": "CURATED_KNOWLEDGE",
        "kbVersion": _GUIDANCE["kbVersion"],
        "reviewStatus": _GUIDANCE["reviewStatus"],
        "guidanceKey": key,
        "severityExplanation": entry["severityExplanation"],
        "urgency": entry["urgency"],
        "whatToDoNext": next_steps,
        "treatmentInfo": entry["treatmentInfo"],
        "lifestyle": _GUIDANCE["common"]["lifestyle"],
        "warningSigns": _GUIDANCE["common"]["warningSigns"],
        "warningSignsAction": _GUIDANCE["common"]["warningSignsAction"],
        "careCentres": centres,
        "centresNote": None if centres or not referable else "No verified care centres are configured yet.",
    }
