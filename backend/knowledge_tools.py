"""Checks and exports for the curated knowledge base.

    python knowledge_tools.py check       validates both JSON files (exit 1 on problems)
    python knowledge_tools.py checklist   writes docs/clinical_review_checklist.md for sign-off
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

KB = Path(__file__).resolve().parent / "knowledge"
DOCS = Path(__file__).resolve().parent.parent / "docs"


def check() -> list[str]:
    g = json.load(open(KB / "dr_guidance.json", encoding="utf-8")); c = json.load(open(KB / "eye_centres.json", encoding="utf-8"))
    p = []
    for k in "01234":
        e = g["grades"].get(k)
        if not e: p.append(f"missing grade {k}"); continue
        for f in ("severityExplanation", "urgency", "whatToDoNext", "treatmentInfo", "mustMention"):
            if f not in e: p.append(f"grade {k}: missing {f}")
        for pat in e.get("mustMention", []):
            try: re.compile(pat)
            except re.error: p.append(f"grade {k}: bad regex {pat}")
    seen = set()
    for x in c["centres"]:
        if x["id"] in seen: p.append(f"duplicate centre id {x['id']}")
        seen.add(x["id"])
        if x["verified"]:
            for f in ("website", "verifiedOn", "sourceUrl"):
                if not x.get(f): p.append(f"{x['id']}: marked verified but {f} is empty")
    if g["reviewStatus"] != "CLINICALLY_REVIEWED":
        p.append(f"INFO guidance reviewStatus is {g['reviewStatus']} (UI shows a draft notice)")
    unv = [x["id"] for x in c["centres"] if not x["verified"]]
    if unv: p.append(f"INFO {len(unv)} centres unverified (hidden unless RETINASCOPE_SHOW_UNVERIFIED_CENTRES=1): {', '.join(unv)}")
    return p


def checklist() -> Path:
    g = json.load(open(KB / "dr_guidance.json", encoding="utf-8"))
    L = ["# Clinical review checklist: RetinaScope patient guidance", "",
         f"Knowledge base version {g['kbVersion']}, status **{g['reviewStatus']}**.", "",
         "Please read each statement as a patient would see it. Mark each row, correct wording in `backend/knowledge/dr_guidance.json`, "
         "then set `\"reviewStatus\": \"CLINICALLY_REVIEWED\"` (this removes the on-screen draft notice).", "",
         "References to check against: " + "; ".join(g["referencesToCheckAgainst"]), ""]
    names = {"0": "Level 0, No DR", "1": "Level 1, Mild", "2": "Level 2, Moderate", "3": "Level 3, Severe", "4": "Level 4, Proliferative"}
    for k, e in g["grades"].items():
        L += [f"## {names[k]}", "", "| Statement | Text | OK / Change |", "|---|---|---|",
              f"| Severity explanation | {e['severityExplanation']} | |", f"| Urgency | {e['urgency']['text']} | |",
              f"| Next steps | {' / '.join(e['whatToDoNext'])} | |", f"| Treatment information | {e['treatmentInfo'] or 'none'} | |", ""]
    L += ["## Advice shown at every level", "", "| Statement | OK / Change |", "|---|---|"]
    L += [f"| {t} | |" for t in g["common"]["lifestyle"]] + [f"| Warning sign: {t} | |" for t in g["common"]["warningSigns"]]
    L += [f"| {g['common']['warningSignsAction']} | |", "", "Reviewer: ____________  Date: ________  Signature: ____________", ""]
    DOCS.mkdir(exist_ok=True)
    out = DOCS / "clinical_review_checklist.md"; out.write_text("\n".join(L), encoding="utf-8"); return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check":
        probs = check()
        for x in probs: print(("note: " if x.startswith("INFO") else "PROBLEM: ") + x.replace("INFO ", ""))
        sys.exit(1 if any(not x.startswith("INFO") for x in probs) else 0)
    print("wrote", checklist())
