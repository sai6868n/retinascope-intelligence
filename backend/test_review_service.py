"""Run from backend/:  python -m unittest test_review_service -v"""
import json
import os
import random
import tempfile
import unittest
from unittest import mock

from services.llm_client import get_llm_client
from services.review_service import ReviewService
from training import synth


class Fake:
    """Stands in for the real model. `reply` is text, or an Exception to raise."""
    def __init__(self, reply): self.reply, self.calls = reply, 0
    def generate(self, messages):
        self.calls += 1
        assert [m["role"] for m in messages] == ["system", "user"]
        if isinstance(self.reply, Exception): raise self.reply
        return self.reply(messages) if callable(self.reply) else self.reply


def case(scenario="grade3", seed=1):
    return synth.sample_case(random.Random(seed), scenario)


def template_reply(sr):
    r = ReviewService(llm_client=None).generate(sr)["review"]
    return {"screeningSummary": r["summary"], "patientExplanation": r["patientExplanation"]}


class ReviewLLMTest(unittest.TestCase):
    def test_off_by_default_uses_template(self):
        out = ReviewService(llm_client=None).generate(case())
        g = out["grounding"]
        self.assertEqual(g["method"], "deterministic-template"); self.assertFalse(g["llm"]["enabled"]); self.assertTrue(g["validated"])
        self.assertIn("patientExplanation", out["review"])

    def test_good_llm_output_is_used(self):
        sr = case(); fake = Fake(json.dumps(template_reply(sr)))
        out = ReviewService(llm_client=fake).generate(sr)
        self.assertEqual((fake.calls, out["grounding"]["method"], out["grounding"]["llm"]["used"]), (1, "llm-validated", True))

    def test_llm_may_reword_but_keep_facts(self):
        sr = case(); t = template_reply(sr)
        t["patientExplanation"] = "In simple words: " + t["patientExplanation"]
        out = ReviewService(llm_client=Fake(json.dumps(t))).generate(sr)
        self.assertEqual(out["grounding"]["method"], "llm-validated")
        self.assertTrue(out["review"]["patientExplanation"].startswith("In simple words"))

    def _rejected(self, sr, reply, expect_in_problems=None):
        out = ReviewService(llm_client=Fake(reply)).generate(sr)
        g = out["grounding"]
        self.assertEqual(g["method"], "deterministic-template"); self.assertTrue(g["llm"]["attempted"]); self.assertFalse(g["llm"]["used"])
        self.assertEqual(out["review"]["summary"], ReviewService(llm_client=None).generate(sr)["review"]["summary"])  # template shown
        if expect_in_problems: self.assertTrue(any(expect_in_problems in p for p in g["llm"]["problems"]), g["llm"]["problems"])

    def test_changed_digit_rejected(self):
        sr = case("grade4"); t = template_reply(sr)
        px = sr["segmentation"]["channels"]["haemorrhages"]["pixelCount"]
        t["screeningSummary"] = t["screeningSummary"].replace(f"{px:,}", f"{px + 9:,}", 1)
        self._rejected(sr, json.dumps(t), "number")

    def test_dropped_number_rejected(self):
        sr = case(); t = template_reply(sr)
        t["screeningSummary"] = t["screeningSummary"].split(" The IDRiD")[0] + " Ophthalmologist confirmation is required."
        self._rejected(sr, json.dumps(t), "missing numbers")

    def test_false_quality_claim_rejected(self):
        sr = case(); t = template_reply(sr)
        t["screeningSummary"] = "The uploaded image did not meet the configured quality threshold. " + t["screeningSummary"]
        self._rejected(sr, json.dumps(t), "quality")

    def test_invented_centre_and_missing_confirmation_rejected(self):
        sr = case(); t = template_reply(sr)
        t["patientExplanation"] = t["patientExplanation"].replace("ophthalmologist", "doctor") + " Visit Sankara Nethralaya."
        self._rejected(sr, json.dumps(t))

    def test_garbage_and_crash_fall_back(self):
        self._rejected(case(), "Sure! Here is the report you asked for")
        self._rejected(case(), RuntimeError("CUDA out of memory"), "LLM error")

    def test_ineligible_cases_never_call_the_llm(self):
        missing = case(); missing["prediction"] = None
        for sr, why in ((case("recapture"), "recapture"), (missing, "DR classification missing")):
            fake = Fake(json.dumps({"screeningSummary": "x", "patientExplanation": "y"}))
            out = ReviewService(llm_client=fake).generate(sr)
            self.assertEqual(fake.calls, 0); self.assertIn(why, out["grounding"]["llm"]["fallbackReason"])

    def test_env_switch(self):
        with mock.patch.dict(os.environ, {"RETINASCOPE_LLM": "off"}):
            self.assertIsNone(get_llm_client())
        with mock.patch.dict(os.environ, {"RETINASCOPE_LLM": "local"}, clear=False):
            os.environ.pop("RETINASCOPE_LLM_ADAPTER_DIR", None)
            with self.assertRaises(ValueError): get_llm_client()
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"RETINASCOPE_LLM": "local", "RETINASCOPE_LLM_ADAPTER_DIR": d}):
            c = get_llm_client(); self.assertEqual(c.adapter_dir, d); self.assertIsNone(c._model)  # lazy: nothing loaded yet
        with mock.patch.dict(os.environ, {"RETINASCOPE_LLM": "banana"}):
            with self.assertRaises(ValueError): get_llm_client()


if __name__ == "__main__":
    unittest.main()


class QualityMissingAndCentresTest(unittest.TestCase):
    def test_quality_error_no_longer_discards_a_real_dr_result(self):
        sr = case(); sr["quality"] = None
        out = ReviewService(llm_client=None).generate(sr)
        s = out["review"]["summary"]
        self.assertIn("Level 3", s); self.assertNotIn("No downstream evidence", s); self.assertIn("quality assessment was unavailable", s)
        self.assertEqual(out["review"]["patientGuidance"]["guidanceKey"], "3")

    def test_quality_and_classifier_both_missing_still_short_circuits(self):
        out = ReviewService(llm_client=None).generate({"success": True})
        self.assertIn("No downstream evidence", out["review"]["summary"])

    def test_llm_not_used_when_quality_missing(self):
        sr = case(); sr["quality"] = None
        fake = Fake("{}"); out = ReviewService(llm_client=fake).generate(sr)
        self.assertEqual(fake.calls, 0); self.assertIn("quality assessment missing", out["grounding"]["llm"]["fallbackReason"])

    def test_centres_hidden_until_verified_unless_demo_switch(self):
        from services.guidance_service import get_care_centres
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RETINASCOPE_SHOW_UNVERIFIED_CENTRES", None)
            self.assertEqual(get_care_centres("Telangana")["centres"], [])
        with mock.patch.dict(os.environ, {"RETINASCOPE_SHOW_UNVERIFIED_CENTRES": "1"}):
            c = get_care_centres("Telangana")["centres"]
            self.assertEqual(c[0]["state"], "Telangana"); self.assertFalse(c[0]["verified"])


class UrgencyGuardTest(unittest.TestCase):
    def test_softened_urgency_is_rejected(self):
        sr = case("grade4"); t = template_reply(sr)
        t["patientExplanation"] = t["patientExplanation"].replace("urgently", "when you have time").replace("urgent", "convenient")
        out = ReviewService(llm_client=Fake(json.dumps(t))).generate(sr)
        self.assertEqual(out["grounding"]["method"], "deterministic-template")
        self.assertTrue(any("urgency wording" in p for p in out["grounding"]["llm"]["problems"]), out["grounding"]["llm"]["problems"])
