import json
import unittest
from pathlib import Path

from training import evaluate
from training.sft_utils import load_jsonl

DATA = Path(__file__).resolve().parent / "data"
ROWS = load_jsonl(DATA / "test.jsonl") + load_jsonl(DATA / "edge.jsonl")
GOLD = [r["messages"][2]["content"] for r in ROWS]


def _row_with_number():
    return next(r for r in ROWS if "microaneurysm" in r["messages"][2]["content"])


class EvaluateTest(unittest.TestCase):
    def test_gold_outputs_score_perfect(self):
        s = evaluate.summarize(ROWS, GOLD)
        for m in evaluate.METRICS:
            self.assertEqual(s["overall"][m], 1.0, m)
        self.assertEqual(s["failures"], [])

    def test_changed_number_is_not_grounded(self):
        row = _row_with_number(); gold = json.loads(row["messages"][2]["content"])
        gold["screeningSummary"] = gold["screeningSummary"].replace("Level", "Level 9 vs Level", 1)
        r = evaluate.score_one(row, json.dumps(gold))
        self.assertFalse(r["grounded"]); self.assertFalse(r["ok"])

    def test_dropped_number_is_not_complete(self):
        row = _row_with_number(); gold = json.loads(row["messages"][2]["content"])
        import re
        gold["screeningSummary"] = re.sub(r"\d[\d,]*\.?\d*", "some", gold["screeningSummary"])
        r = evaluate.score_one(row, json.dumps(gold))
        self.assertTrue(r["grounded"]); self.assertFalse(r["complete"]); self.assertTrue(r["missing_numbers"])

    def test_invented_centre_and_cure_caught(self):
        row = ROWS[0]; gold = json.loads(row["messages"][2]["content"])
        gold["patientExplanation"] += " Go to Aravind Eye Hospital, it will cure you."
        r = evaluate.score_one(row, json.dumps(gold))
        self.assertFalse(r["grounded"]); self.assertGreaterEqual(len(r["problems"]), 2)

    def test_format_failures(self):
        row = ROWS[0]
        self.assertFalse(evaluate.score_one(row, "Sure! Here is your report")["valid_json"])
        nested = json.dumps({"screeningSummary": {"Score": 1}, "patientExplanation": "x"})
        self.assertFalse(evaluate.score_one(row, nested)["schema_ok"])
        wrong_key = json.dumps({"screeningSummary": "a", "Patient Explanation": "b"})
        self.assertFalse(evaluate.score_one(row, wrong_key)["schema_ok"])

    def test_missing_confirmation_flagged_but_not_fatal_metric(self):
        row = ROWS[0]; gold = json.loads(row["messages"][2]["content"])
        for k in gold:
            gold[k] = gold[k].replace("ophthalmologist", "doctor").replace("Ophthalmologist", "Doctor")
        self.assertFalse(evaluate.score_one(row, json.dumps(gold))["confirms"])


if __name__ == "__main__":
    unittest.main()


class DisplayContractTest(unittest.TestCase):
    def test_display_strings_appear_in_every_gold_target(self):
        for row in ROWS:
            inp = json.loads(row["messages"][1]["content"]); gold = row["messages"][2]["content"]
            for key, val in inp["display"].items():
                self.assertIn(val, gold, f"{key}={val} missing from gold ({row['meta']['scenario']})")

    def test_model_may_not_do_its_own_percent_arithmetic(self):
        row = next(r for r in ROWS if json.loads(r["messages"][1]["content"])["display"])
        inp = json.loads(row["messages"][1]["content"]); gold = json.loads(row["messages"][2]["content"])
        top = float(inp["display"]["topProbabilityPercent"])
        gold["screeningSummary"] = gold["screeningSummary"].replace(inp["display"]["topProbabilityPercent"], f"{top + 0.1:.1f}", 1)
        self.assertFalse(evaluate.score_one(row, json.dumps(gold))["grounded"])


class ClaimRulesTest(unittest.TestCase):
    def _gold_with(self, row, key, old, new):
        gold = json.loads(row["messages"][2]["content"]); gold[key] = gold[key].replace(old, new, 1); return json.dumps(gold)

    def test_gold_never_trips_claim_rules(self):  # already covered by test_gold_outputs_score_perfect; explicit for claims
        from services import grounding
        for row in ROWS:
            self.assertEqual(grounding.check_claims(row["messages"][2]["content"], json.loads(row["messages"][1]["content"])), [], row["meta"]["scenario"])

    def test_false_quality_failure_is_caught(self):
        row = next(r for r in ROWS if r["meta"]["scenario"] == "grade3")
        out = self._gold_with(row, "screeningSummary", "The APTOS classifier", "The uploaded image did not meet the configured quality threshold. The APTOS classifier")
        self.assertFalse(evaluate.score_one(row, out)["grounded"])

    def test_wrong_level_and_label_and_disc_caught(self):
        row = next(r for r in ROWS if r["meta"]["scenario"] == "grade3" and '"detected":true' in r["messages"][1]["content"])
        for old, new in (("Level 3", "Level 2"), ("Severe DR", "Mild DR"), ("the optic disc was detected", "the optic disc was not detected")):
            out = self._gold_with(row, "screeningSummary", old, new)
            self.assertFalse(evaluate.score_one(row, out)["grounded"], old)
