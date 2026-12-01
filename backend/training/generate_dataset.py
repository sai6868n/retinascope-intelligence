"""Step 3: build the SFT dataset.

    cd backend && python -m training.generate_dataset [--n 1200] [--seed 42]

Pipeline per example:
  synth.sample_case()          fake /api/screen result (no model runs)
  -> build_fact_packet()       YOUR real code
  -> build_guidance()          YOUR real code
  -> flatten_for_llm()         what the LLM will actually see (INPUT)
  -> target_for()              the ideal report (OUTPUT / label)
  -> grounding.check()         reject anything not traceable to the input
Writes data/{train,val,test,edge}.jsonl and data/stats.json.

This script never loads your trained models (only the one constant
fact_packet reads from them is stubbed below).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import types
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# fact_packet imports one constant from the real models package, which pulls in
# TensorFlow. Data generation must not need your trained models, so stub it.
_m = types.ModuleType("models"); _a = types.ModuleType("models.aptos_classifier")
_a.REFERABLE_CLASSES = {2, 3, 4}; sys.modules.setdefault("models", _m); sys.modules.setdefault("models.aptos_classifier", _a)

from services.fact_packet import build_fact_packet                       # noqa: E402
from services.guidance_service import build_guidance                     # noqa: E402
from services.review_service import _deterministic_narrative, _validate_narrative  # noqa: E402
from services import grounding                                           # noqa: E402
from services.llm_contract import build_messages, compose_patient_explanation, flatten_for_llm  # noqa: E402
from training import synth                                               # noqa: E402

DATA = Path(__file__).resolve().parent / "data"

def target_for(fp: dict) -> dict:
    """The LLM writes ONLY the two free-text fields. keyFindings, modelEvidence,
    referralExplanation and limitations stay deterministic (code writes what code
    can write): a shorter output is faster to train, cheaper to run, and leaves
    less room to hallucinate. Step 6 merges the LLM's two fields into the full
    narrative."""
    n = _deterministic_narrative(fp)
    return {"screeningSummary": n["screeningSummary"], "patientExplanation": compose_patient_explanation(fp["guidance"])}


def make_example(screening_result: dict, scenario: str) -> dict:
    fp = build_fact_packet(screening_result)
    fp["guidance"] = build_guidance(fp)
    inp, tgt = flatten_for_llm(fp), target_for(fp)
    problems = grounding.check(tgt, inp)
    merged = dict(_deterministic_narrative(fp)); merged.update(tgt)   # what production will show
    if problems or not _validate_narrative(merged, fp):
        raise AssertionError(f"{scenario}: bad target {problems}")
    return {"messages": build_messages(inp) + [{"role": "assistant", "content": json.dumps(tgt, ensure_ascii=False, separators=(",", ":"))}],
            "meta": {"scenario": scenario, "grade": inp["aptos"].get("predictedGrade") if isinstance(inp.get("aptos"), dict) else None}}


def edge_cases(rng) -> list[tuple[str, dict]]:
    """Hand-built awkward inputs. Held out from training: they measure whether the
    model copes with situations the random sampler rarely produces."""
    def base(grade=3, **kw):
        return synth.build_result(rng, grade, **kw)
    cases = []
    r = base(3); r["segmentation"] = None; r["vessels"] = None; r["gradcam"] = {"available": False, "error": "failed"}
    cases.append(("only_classifier", r))
    r = base(4)
    for k in ("microaneurysms", "haemorrhages", "hardExudates", "softExudates"):
        r["segmentation"]["channels"][k] = {"pixelCount": 0, "areaPercent": 0.0}
    cases.append(("grade4_zero_lesions", r))
    r = base(0); r["segmentation"]["channels"]["haemorrhages"] = {"pixelCount": 250000, "areaPercent": round(250000 / synth.SEG_CANVAS * 100, 3)}
    cases.append(("grade0_huge_haemorrhage", r))
    r = base(1, borderline=True); r["prediction"]["probabilities"] = {"0": 0.34, "1": 0.36, "2": 0.30, "3": 0.0, "4": 0.0}
    r["prediction"]["referableProbability"] = 0.30; r["prediction"]["referable"] = True
    cases.append(("threshold_exact_boundary", r))
    r = base(2); r["segmentation"]["channels"]["opticDisc"] = {"pixelCount": 0}
    cases.append(("optic_disc_not_detected", r))
    r = base(2); r["vessels"]["fovMaskApplied"] = False
    cases.append(("vessel_no_fov_mask", r))
    r = base(0)
    for k in ("microaneurysms", "haemorrhages", "hardExudates", "softExudates"):
        r["segmentation"]["channels"][k] = {"pixelCount": 0, "areaPercent": 0.0}
    cases.append(("clean_zero_everything", r))
    cases.append(("review_recommended_grade3", base(3, status="REVIEW_RECOMMENDED")))
    r = base(3); r["prediction"] = None
    cases.append(("prediction_missing", r))
    r = {"success": True}
    cases.append(("empty_result", r))
    r = base(2); r["gradcam"] = None
    cases.append(("gradcam_key_null", r))
    cases.append(("recapture", synth.sample_case(rng, "recapture")))
    return cases


def selftest_grounding(example: dict) -> None:
    """Negative control: a verifier that never fails proves nothing. Corrupt a
    good target three ways and confirm each is caught."""
    inp = json.loads(example["messages"][1]["content"]); good = json.loads(example["messages"][2]["content"])
    assert grounding.check(good, inp) == []
    wrong_number = json.loads(json.dumps(good).replace("Level 3", "Level 7").replace("Level 0", "Level 7")
                              .replace("Level 1", "Level 7").replace("Level 2", "Level 7").replace("Level 4", "Level 7"))
    assert any("number" in p for p in grounding.check(wrong_number, inp)), "wrong number not caught"
    hallucinated = dict(good, patientExplanation=good["patientExplanation"] + " Visit L V Prasad Eye Institute.")
    assert any("care centre" in p for p in grounding.check(hallucinated, inp)), "invented centre not caught"
    drug = dict(good, patientExplanation=good["patientExplanation"] + " Insulin 40 mg will cure it.")
    assert len(grounding.check(drug, inp)) >= 2, "unsupported drug/cure claim not caught"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=1200); ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    names, weights = zip(*synth.SCENARIOS)

    examples, seen = [], set()
    while len(examples) < args.n:
        sc = rng.choices(names, weights)[0]
        ex = make_example(synth.sample_case(rng, sc), sc)
        h = hashlib.md5(ex["messages"][1]["content"].encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h); examples.append(ex)

    rng.shuffle(examples)
    n_val = n_test = args.n // 10
    splits = {"test": examples[:n_test], "val": examples[n_test:n_test + n_val], "train": examples[n_test + n_val:]}
    edge = [make_example(r, name) for name, r in edge_cases(rng)]
    splits["edge"] = edge
    selftest_grounding(splits["train"][0])

    DATA.mkdir(exist_ok=True)
    for name, rows in splits.items():
        with open(DATA / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    all_rows = [r for rows in splits.values() for r in rows]
    plen = [len(r["messages"][1]["content"]) for r in all_rows]; tlen = [len(r["messages"][2]["content"]) for r in all_rows]
    stats = {"seed": args.seed, "counts": {k: len(v) for k, v in splits.items()},
             "trainScenarios": dict(Counter(r["meta"]["scenario"] for r in splits["train"])),
             "trainGrades": dict(Counter(str(r["meta"]["grade"]) for r in splits["train"])),
             "promptChars": {"min": min(plen), "mean": sum(plen) // len(plen), "max": max(plen)},
             "targetChars": {"min": min(tlen), "mean": sum(tlen) // len(tlen), "max": max(tlen)},
             "approxMaxTokensPerExample": (max(p + t for p, t in zip(plen, tlen)) + len(build_messages({})[0]['content'])) // 3,
             "allExamplesGroundedAndValid": True}
    json.dump(stats, open(DATA / "stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
