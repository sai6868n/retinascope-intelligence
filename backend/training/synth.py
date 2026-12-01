"""Synthetic screening-result sampler.

Produces dicts shaped exactly like ScreeningService.run() output, so the
REAL build_fact_packet() / build_guidance() process them. No model runs.

LABELS and THRESHOLD were confirmed against the real models/aptos_classifier.py
(CLASS_LABELS, REFERRAL_THRESHOLD = 0.30).
"""
from __future__ import annotations

import math
import random

LABELS = {0: "No DR", 1: "Mild DR", 2: "Moderate DR", 3: "Severe DR", 4: "Proliferative DR"}
THRESHOLD = 0.30
SEG_CANVAS = 768 * 768      # 589,824: matches your screenshot (113,923 px = 19.315%)
VESSEL_CANVAS = 512 * 512

# Rough median predicted-lesion pixels by DR grade (segmentation is noisy,
# so we multiply by log-normal noise and sometimes get "inconsistent" cases).
_MEDIANS = {
    "microaneurysms": [150, 600, 1500, 2200, 2500],
    "haemorrhages":   [800, 4000, 25000, 90000, 110000],
    "hardExudates":   [300, 2000, 12000, 35000, 40000],
    "softExudates":   [100, 500, 3000, 20000, 30000],
}

SCENARIOS = [("grade0", .15), ("grade1", .15), ("grade2", .15), ("grade3", .15), ("grade4", .15),
             ("borderline", .07), ("recapture", .06), ("review_recommended", .07), ("partial_failure", .05)]


def _probs(rng: random.Random, grade: int, borderline: bool = False) -> list[float]:
    if borderline:  # grade 0/1 but P(grade>=2) >= threshold -> the two referral rules disagree
        p_top = rng.uniform(0.42, 0.55)
        r = rng.uniform(THRESHOLD, min(0.45, 0.98 - p_top))
        p2 = r * rng.uniform(0.7, 0.95)
        p = [0.0] * 5
        p[grade], p[2], p[3] = p_top, p2, r - p2
        p[1 if grade == 0 else 0] = 1 - p_top - r
    else:
        p_top = rng.uniform(0.5, 0.97)
        w = [0.0 if j == grade else math.exp(-abs(j - grade) * rng.uniform(0.9, 1.6)) * rng.uniform(0.3, 1.0) for j in range(5)]
        s = sum(w)
        p = [p_top if j == grade else (1 - p_top) * w[j] / s for j in range(5)]
    return [round(x, 4) for x in p]


def _quality(rng, status):
    base = {"PASS": rng.uniform(70, 98), "REVIEW_RECOMMENDED": rng.uniform(50, 70), "RECAPTURE_REQUIRED": rng.uniform(10, 50)}[status]
    dim = lambda: round(min(100, max(0, base + rng.uniform(-8, 8))), 1)
    return {
        "quality": {"overallScore": round(base, 1), "status": status,
                    "dimensionScores": {"focus": dim(), "illumination": dim(), "fov": dim(), "retinal_visibility": dim()}},
        "recapture": {"required": status == "RECAPTURE_REQUIRED"},
    }


def _segmentation(rng, grade):
    ch = {}
    for name, med in _MEDIANS.items():
        px = int(min(SEG_CANVAS * 0.4, med[grade] * math.exp(rng.gauss(0, 0.6))))
        ch[name] = {"pixelCount": px, "areaPercent": round(px / SEG_CANVAS * 100, 3)}
    ch["opticDisc"] = {"pixelCount": rng.randint(3000, 9000) if rng.random() > 0.05 else 0}
    return {"channels": ch}


def _vessels(rng):
    fov_px = VESSEL_CANVAS * rng.uniform(0.62, 0.8)
    px = int(fov_px * rng.uniform(0.08, 0.2))
    return {"pixelCount": px, "fovMaskApplied": rng.random() > 0.1,
            "areaPercentOfFov": round(px / fov_px * 100, 3), "areaPercentOfCanvas": round(px / VESSEL_CANVAS * 100, 3)}


def build_result(rng, grade, *, status="PASS", borderline=False, fail=()):
    probs = _probs(rng, grade, borderline)
    ref_prob = round(probs[2] + probs[3] + probs[4], 4)
    r = {
        "success": True,
        "quality": _quality(rng, status),
        "prediction": {"grade": grade, "label": LABELS[grade], "probabilities": {str(i): p for i, p in enumerate(probs)},
                       "referableProbability": ref_prob, "referable": ref_prob >= THRESHOLD, "threshold": THRESHOLD},
        "model": {"name": "APTOS EfficientNetB0"},
    }
    if "gradcam" in fail or rng.random() < 0.05:
        r["gradcam"] = {"available": False, "error": "Grad-CAM generation failed."}
    else:
        r["gradcam"] = {"available": True, "targetClass": grade, "targetLabel": f"Level {grade} — {LABELS[grade]}", "classProbability": probs[grade]}
    r["segmentation"] = None if "segmentation" in fail else _segmentation(rng, grade)
    r["vessels"] = None if "vessels" in fail else _vessels(rng)
    return r


def sample_case(rng: random.Random, scenario: str) -> dict:
    if scenario.startswith("grade"):
        return build_result(rng, int(scenario[-1]))
    if scenario == "borderline":
        return build_result(rng, rng.choice([0, 1]), borderline=True)
    if scenario == "recapture":
        return {"success": True, "quality": _quality(rng, "RECAPTURE_REQUIRED"), "downstreamReady": False,
                "prediction": None, "segmentation": None, "vessels": None, "model": {"name": "APTOS EfficientNetB0"}}
    if scenario == "review_recommended":
        return build_result(rng, rng.randint(0, 4), status="REVIEW_RECOMMENDED")
    if scenario == "partial_failure":
        fail = rng.sample(["segmentation", "vessels", "gradcam"], rng.randint(1, 3))
        return build_result(rng, rng.randint(0, 4), fail=fail)
    raise ValueError(scenario)
