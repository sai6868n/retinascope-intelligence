"""Grounding checker -- decides whether a generated report is faithful to
the facts it was given. Used (1) to QA the training data now, (2) to score
the fine-tuned model in Step 5, and (3) to become the production validator
that guards the LLM in review_service.py.

Principle: every claim the model makes must be traceable to the input.
Four checks:
  1. NUMBERS   every number in the output must appear in the input
               (exactly as given, including pre-formatted strings in `display`).
  2. TERMS     treatment/drug words may appear only if the input contains them.
  3. ENTITIES  no care-centre names (the LLM is never given any), no "cure".
  4. CLAIMS    qualitative statements ("failed the quality gate", "Level 3", "optic disc
               not detected", "classification unavailable") are allowed only when the facts
               say so. Numbers alone cannot catch these: the Step 5 model wrote a false
               "did not meet the quality threshold" with no number in it.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

_NUM = re.compile(r"\d[\d,]*\.?\d*")
CONSTANT_NUMBERS = {2.0}   # the fixed rule text "Level >= 2"
TREATMENT_TERMS = ["laser", "injection", "injected", "surgery", "vitrectomy", "insulin", "metformin",
                   "bevacizumab", "ranibizumab", "aflibercept", "tablet", "eye drops"]
_FORBIDDEN = [re.compile(r"\bcure[sd]?\b", re.I), re.compile(r"\bguarantee[sd]?\b", re.I), re.compile(r"\b\d+\s?mg\b", re.I)]

_CENTRES = [c["name"].lower() for c in
            json.load(open(Path(__file__).resolve().parent.parent / "knowledge" / "eye_centres.json", encoding="utf-8"))["centres"]]


def _walk(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from _walk(v)
    else:
        yield x


def _numbers_in(text: str) -> list[float]:
    out = []
    for m in _NUM.findall(text):
        m = m.replace(",", "").rstrip(".")
        if m:
            out.append(float(m))
    return out


def numbers_in(text: str) -> set[float]:
    return {round(n, 6) for n in _numbers_in(text)}


def allowed_numbers(input_obj) -> set[float]:
    allowed = set(CONSTANT_NUMBERS)
    for leaf in _walk(input_obj):
        if isinstance(leaf, bool) or leaf is None:
            continue
        if isinstance(leaf, (int, float)):
            # Raw values only. Percent forms (x*100, rounded) are accepted ONLY when code
            # supplies them as strings in the `display` block: the model must not do arithmetic.
            allowed.add(round(float(leaf), 6))
        elif isinstance(leaf, str):
            allowed.update(round(n, 6) for n in _numbers_in(leaf))
    return allowed


def check(output_obj: dict, input_obj: dict) -> list[str]:
    """Returns a list of violations (empty list = grounded)."""
    text = json.dumps(output_obj, ensure_ascii=False)
    low = text.lower()
    input_low = json.dumps(input_obj, ensure_ascii=False).lower()
    problems = []
    allowed = allowed_numbers(input_obj)
    for n in _numbers_in(text):
        if round(n, 6) not in allowed:
            problems.append(f"number not in facts: {n:g}")
    for term in TREATMENT_TERMS:
        if term in low and term not in input_low:
            problems.append(f"unsupported term: {term}")
    for name in _CENTRES:
        if name in low:
            problems.append(f"care centre named: {name}")
    for pat in _FORBIDDEN:
        if pat.search(text):
            problems.append(f"forbidden phrase: {pat.pattern}")
    problems += check_claims(text, input_obj)
    return problems


# ---- Claim rules ---------------------------------------------------------------------
_LABELS = ("No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR")
_LABEL_RE = re.compile(r"\b(" + "|".join(_LABELS) + r")\b")
_LEVEL_RE = re.compile(r"\bLevel\s+(\d)\b")
_QUALITY_CLAIM = re.compile(r"quality (threshold|gate)|recapture|did not meet", re.I)
_CLASSIFICATION_UNAVAILABLE = re.compile(r"(classification|classifier)[^.]{0,60}(unavailable|not available|produced no output)|no (dr )?classification", re.I)
_DISC_NOT = re.compile(r"optic disc was not detected", re.I)
_DISC_YES = re.compile(r"optic disc was detected", re.I)


def _aptos(inp):
    a = inp.get("aptos")
    return a if isinstance(a, dict) and "_missing" not in a and a.get("predictedGrade") is not None else None


def check_claims(text: str, inp: dict) -> list[str]:
    problems = []
    quality = inp.get("quality") if isinstance(inp.get("quality"), dict) else {}
    recapture = bool(quality.get("recaptureRequired"))
    aptos = _aptos(inp)

    if _QUALITY_CLAIM.search(text) and not recapture:
        problems.append("claims an image-quality failure the facts do not report")
    if _CLASSIFICATION_UNAVAILABLE.search(text) and aptos is not None:
        problems.append("says DR classification is unavailable but the facts contain one")
    if _CLASSIFICATION_UNAVAILABLE.search(text) is None and aptos is None and not recapture and _LEVEL_RE.search(text):
        problems.append("states a DR level but the facts contain no DR classification")
    if aptos is not None:
        grades = {int(aptos["predictedGrade"])}
        g = inp.get("gradcam")
        if isinstance(g, dict) and isinstance(g.get("targetClass"), int):
            grades.add(g["targetClass"])
        for m in _LEVEL_RE.findall(text):
            if int(m) not in grades:
                problems.append(f"wrong DR level: Level {m}")
        for lab in _LABEL_RE.findall(text):
            if lab != aptos.get("predictedLabel"):
                problems.append(f"wrong DR label: {lab}")
    disc = (inp.get("idrid") or {}).get("opticDisc") if isinstance(inp.get("idrid"), dict) else None
    if isinstance(disc, dict) and isinstance(disc.get("detected"), bool):
        if _DISC_NOT.search(text) and disc["detected"]:
            problems.append("says optic disc not detected, facts say detected")
        if _DISC_YES.search(text) and not disc["detected"]:
            problems.append("says optic disc detected, facts say not detected")
    return problems
