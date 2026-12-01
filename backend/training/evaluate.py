"""Step 5: score model outputs against the facts they were given.

Pure Python (no torch). The Colab notebook generates the outputs; this module
judges them, so the judging logic is unit-tested here.

A report counts as OK only if ALL of these hold:
  valid_json  output parses as a JSON object
  schema_ok   exactly the keys screeningSummary + patientExplanation, both non-empty strings
  grounded    grounding.check() finds nothing invented (numbers, treatments, centres, cures)
  complete    every number in the gold report also appears (catches OMISSIONS, which
              "grounded" cannot see)
Reported separately: exact_match (identical to gold) and confirms (mentions
ophthalmologist confirmation).
"""
from __future__ import annotations

import json
from collections import defaultdict

from services import grounding
from training.sft_utils import parse_report

KEYS = {"screeningSummary", "patientExplanation"}


def _nums(text: str) -> set[float]:
    return grounding.numbers_in(text)


def score_one(row: dict, output_text: str) -> dict:
    inp = json.loads(row["messages"][1]["content"])
    gold = json.loads(row["messages"][2]["content"])
    parsed = parse_report(output_text)
    valid = parsed is not None
    schema = valid and set(parsed) == KEYS and all(isinstance(v, str) and v.strip() for v in parsed.values())
    problems = grounding.check(parsed, inp) if schema else ([] if not valid else ["schema"])
    missing = sorted(_nums(json.dumps(gold)) - _nums(json.dumps(parsed))) if schema else []
    r = {
        "valid_json": valid,
        "schema_ok": bool(schema),
        "grounded": bool(schema) and not problems,
        "complete": bool(schema) and not missing,
        "exact_match": parsed == gold,
        "confirms": bool(schema) and "ophthalmologist" in json.dumps(parsed).lower(),
        "problems": problems if valid else ["invalid JSON"],
        "missing_numbers": missing,
        "scenario": row.get("meta", {}).get("scenario"),
    }
    r["ok"] = r["valid_json"] and r["schema_ok"] and r["grounded"] and r["complete"]
    return r


METRICS = ["valid_json", "schema_ok", "grounded", "complete", "ok", "exact_match", "confirms"]


def summarize(rows: list[dict], outputs: list[str]) -> dict:
    scores = [score_one(r, o) for r, o in zip(rows, outputs)]
    n = len(scores)
    overall = {m: sum(s[m] for s in scores) / n for m in METRICS}
    by_sc = defaultdict(list)
    for s in scores:
        by_sc[s["scenario"]].append(s)
    per_scenario = {k: {"n": len(v), "ok": sum(x["ok"] for x in v) / len(v)} for k, v in sorted(by_sc.items())}
    failures = [{"i": i, "scenario": s["scenario"], "problems": s["problems"][:4], "missing": s["missing_numbers"][:4]}
                for i, s in enumerate(scores) if not s["ok"]]
    return {"n": n, "overall": overall, "perScenario": per_scenario, "failures": failures, "scores": scores}


def format_summary(name: str, summ: dict) -> str:
    o = summ["overall"]
    lines = [f"{name}  (n={summ['n']})"] + [f"  {m:<11} {o[m]*100:5.1f}%" for m in METRICS]
    lines.append("  by scenario (ok%): " + ", ".join(f"{k} {v['ok']*100:.0f}% (n={v['n']})" for k, v in summ["perScenario"].items()))
    for f in summ["failures"][:5]:
        lines.append(f"  FAIL #{f['i']} [{f['scenario']}] {f['problems']} missing={f['missing']}")
    if len(summ["failures"]) > 5:
        lines.append(f"  ... and {len(summ['failures']) - 5} more failures")
    return "\n".join(lines)
