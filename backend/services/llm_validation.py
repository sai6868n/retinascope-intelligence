"""Gate between the LLM and the screen. Nothing the model writes is shown
unless it passes EVERY check here; otherwise the caller uses the template.

Checks (all must pass):
  parse          valid JSON object
  schema         exactly screeningSummary + patientExplanation, non-empty strings
  grounding      services.grounding.check(): no invented numbers, treatments,
                 centres, cures, or false qualitative claims
  completeness   every number in the TEMPLATE version also appears in the LLM version
                 (catches dropped numbers and right-number-wrong-place errors; the
                 template is available at run time, so no gold answer is needed)
  urgency        per-grade key phrases from the knowledge base must be present
  confirmation   the report must say ophthalmologist confirmation is required
"""
from __future__ import annotations

import json
import re

from services import grounding
from services.guidance_service import required_phrases

KEYS = {"screeningSummary", "patientExplanation"}


def validate_llm_output(text: str, flat_input: dict, template_fields: dict) -> tuple[dict | None, list[str]]:
    """Returns (parsed_report, []) if acceptable, else (None, problems)."""
    try:
        parsed = json.loads((text or "").strip())
    except json.JSONDecodeError:
        return None, ["invalid JSON"]
    if not isinstance(parsed, dict) or set(parsed) != KEYS or not all(isinstance(v, str) and v.strip() for v in parsed.values()):
        return None, ["schema: need exactly screeningSummary and patientExplanation as non-empty strings"]

    problems = grounding.check(parsed, flat_input)
    missing = sorted(grounding.numbers_in(json.dumps(template_fields)) - grounding.numbers_in(json.dumps(parsed)))
    if missing:
        problems.append(f"missing numbers from the facts: {missing[:5]}")
    text = json.dumps(parsed).lower()
    for pattern in required_phrases((flat_input.get("guidance") or {}).get("guidanceKey")):
        if not re.search(pattern, text, re.I):
            problems.append(f"urgency wording missing (needs: {pattern})")
    if "ophthalmologist" not in text:
        problems.append("does not state that ophthalmologist confirmation is required")
    return (None, problems) if problems else (parsed, [])
