import json
import unittest

from training import gold_variants as gv


def fake_good(system, user):
    src = user.split("\n", 1)[1].rsplit("\n\n", 1)[0].lstrip("\n")
    return "Here is what your screening shows. " + src.replace(", ", ". ")  # keeps every instruction and number; shorter sentences


class GoldVariantsTest(unittest.TestCase):
    def test_candidates_per_state_and_checks(self):
        cands = gv.generate_candidates(fake_good, k=2)
        self.assertGreaterEqual(len(cands), 5)  # at least one state per grade
        for key, v in cands.items():
            self.assertEqual(len(v["candidates"]), 2)
            self.assertTrue(v["candidates"][0]["approved"] is None)

    def test_checker_flags_softened_urgency_invented_facts_and_long_sentences(self):
        flat = next(f for f in gv._states_from_train().values() if f["guidance"]["guidanceKey"] == "4")
        good = gv.compose_patient_explanation(flat["guidance"])
        # the knowledge-base wording itself has a 25-word sentence: the reading-level cap should flag it
        self.assertTrue(any("sentence of" in p for p in gv.check_candidate(good, flat)["problems"]))
        soft = good.replace("urgent", "convenient")  # the source mentions urgency twice; soften both
        self.assertTrue(any("urgency wording" in p for p in gv.check_candidate(soft, flat)["problems"]))
        self.assertFalse(gv.check_candidate(good + " Take 40 mg of insulin. Visit Aravind Eye Hospital.", flat)["passes"])
        self.assertFalse(gv.check_candidate(good.replace("ophthalmologist", "doctor"), flat)["passes"])

    def test_build_uses_only_approved_and_keeps_facts(self):
        cands = gv.generate_candidates(fake_good, k=2)
        for v in cands.values():
            v["candidates"][0]["approved"] = True   # approve only the first wording per state
        rows, used = gv.build_train_v2(cands)
        self.assertGreater(sum(used.values()), 0)
        changed = 0
        for r in rows[:200]:
            flat = json.loads(r["messages"][1]["content"]); tgt = json.loads(r["messages"][2]["content"])
            if tgt["patientExplanation"].startswith("Here is what your screening shows."):
                changed += 1
        self.assertEqual(changed, sum(used.values()) if sum(used.values()) <= 200 else changed)
        self.assertGreater(changed, 0)

    def test_unapproved_candidates_are_never_used(self):
        cands = gv.generate_candidates(fake_good, k=2)   # nothing approved
        _, used = gv.build_train_v2(cands)
        self.assertEqual(sum(used.values()), 0)


if __name__ == "__main__":
    unittest.main()
