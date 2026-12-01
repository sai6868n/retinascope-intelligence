"""Better target text, with a tiny review burden.

The patient explanation depends ONLY on the guidance state (DR level, and whether
the two referral rules agree), never on patient numbers. So instead of reviewing
hundreds of examples, a clinician reviews a few wordings per state:

  1. candidates : an AI model drafts K plain-language rewordings per state.
                  Every draft is auto-checked (grounding, numbers, key urgency
                  phrases, confirmation, length, sentence length). Failing drafts
                  are marked, not hidden.
  2. REVIEW     : a clinician sets "approved": true on wordings they accept
                  in data/gold_candidates.json.  (the step only a human can do)
  3. build      : training examples get an approved wording chosen at random for
                  their state -> data/train_v2.jsonl (more varied prose, same facts).

    export ANTHROPIC_API_KEY=...   (optional ANTHROPIC_MODEL, default claude-sonnet-5-5)
    python -m training.gold_variants candidates --k 6
    ...clinician edits data/gold_candidates.json...
    python -m training.gold_variants build

The API call is not exercised in the build environment (no key); the pipeline is
tested with a fake generator.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from services import grounding                                         # noqa: E402
from services.guidance_service import required_phrases                 # noqa: E402
from services.llm_contract import compose_patient_explanation          # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
GEN_SYSTEM = (
    "You rewrite medical screening guidance for a patient with little medical background. "
    "Write 70 to 130 words, plain words, short sentences (under 18 words each), warm and calm. "
    "Keep EVERY instruction and its urgency exactly as in the source; never soften or strengthen it. "
    "Do not add facts, numbers, causes, treatments, medicines, doses, hospital names or promises. "
    "Say that an eye specialist (ophthalmologist) must confirm the result. Output only the paragraph."
)


def state_key(user_flat: dict) -> str:
    g = user_flat["guidance"]
    aptos = user_flat.get("aptos") if isinstance(user_flat.get("aptos"), dict) else {}
    agree = aptos.get("referralViewsAgree", True)
    return f"{g['guidanceKey']}|{'agree' if agree else 'disagree'}"


def check_candidate(text: str, flat: dict) -> dict:
    words = text.split()
    sentences = [s for s in re.split(r"[.!?]+\s", text) if s.strip()]
    longest = max((len(s.split()) for s in sentences), default=0)
    problems = grounding.check({"patientExplanation": text}, flat)
    low = text.lower()
    problems += [f"urgency wording missing: {p}" for p in required_phrases(flat["guidance"]["guidanceKey"]) if not re.search(p, low)]
    if "ophthalmologist" not in low:
        problems.append("no ophthalmologist confirmation")
    if not 60 <= len(words) <= 160:
        problems.append(f"length {len(words)} words")
    if longest > 22:
        problems.append(f"sentence of {longest} words")
    return {"passes": not problems, "problems": problems, "words": len(words)}


def anthropic_generate(system: str, user: str) -> str:
    key = os.environ["ANTHROPIC_API_KEY"]
    body = json.dumps({"model": os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5"), "max_tokens": 600, "temperature": 1.0,
                       "system": system, "messages": [{"role": "user", "content": user}]}).encode()
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", body,
                                 {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["content"][0]["text"].strip()


def _states_from_train() -> dict[str, dict]:
    """One representative flat input per state, taken from the training data."""
    states: dict[str, dict] = {}
    for line in open(DATA / "train.jsonl", encoding="utf-8"):
        row = json.loads(line)
        flat = json.loads(row["messages"][1]["content"])
        if flat["guidance"]["guidanceKey"] in ("recapture", "unavailable"):
            continue  # the LLM is never used for these
        states.setdefault(state_key(flat), flat)
    return states


def generate_candidates(generate_fn, k: int = 6) -> dict:
    out = {}
    for key, flat in sorted(_states_from_train().items()):
        g = flat["guidance"]
        source = compose_patient_explanation(g)
        prompt = f"Source guidance (keep its meaning and urgency exactly):\n{source}\n\nRewrite it for the patient."
        cands = []
        for _ in range(k):
            text = generate_fn(GEN_SYSTEM, prompt).strip()
            cands.append({"text": text, "checks": check_candidate(text, flat), "approved": None})
        out[key] = {"source": source, "candidates": cands}
    return out


def build_train_v2(candidates: dict, seed: int = 42) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    approved = {k: [c["text"] for c in v["candidates"] if c.get("approved") is True] for k, v in candidates.items()}
    rows, used = [], {k: 0 for k in approved}
    for line in open(DATA / "train.jsonl", encoding="utf-8"):
        row = json.loads(line)
        flat = json.loads(row["messages"][1]["content"])
        options = approved.get(state_key(flat)) if flat["guidance"]["guidanceKey"] not in ("recapture", "unavailable") else None
        if options:
            text = rng.choice(options)
            target = json.loads(row["messages"][2]["content"])
            if grounding.check({**target, "patientExplanation": text}, flat) or not check_candidate(text, flat)["passes"]:
                raise ValueError(f"approved wording for {state_key(flat)} fails the checks: {text[:80]}")
            target["patientExplanation"] = text
            row["messages"][2]["content"] = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
            used[state_key(flat)] += 1
        rows.append(row)
    return rows, used


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates"); c.add_argument("--k", type=int, default=6)
    sub.add_parser("build")
    a = ap.parse_args()
    if a.cmd == "candidates":
        res = generate_candidates(anthropic_generate, a.k)
        json.dump(res, open(DATA / "gold_candidates.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        ok = sum(x["checks"]["passes"] for v in res.values() for x in v["candidates"]); n = sum(len(v["candidates"]) for v in res.values())
        print(f"{n} candidates written to data/gold_candidates.json ({ok} pass the automatic checks). Now have a clinician set approved:true on the ones they accept.")
    else:
        cand = json.load(open(DATA / "gold_candidates.json", encoding="utf-8"))
        rows, used = build_train_v2(cand)
        with open(DATA / "train_v2.jsonl", "w", encoding="utf-8") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"train_v2.jsonl written ({len(rows)} rows). Examples given an approved wording, by state: {used}")
        missing = [k for k, n in used.items() if n == 0]
        if missing: print("No approved wording for:", missing, "(those keep the template wording)")


if __name__ == "__main__":
    main()
