import json
import unittest
from pathlib import Path

from training.sft_utils import IGNORE, build_example, collate, load_jsonl, parse_report

DATA = Path(__file__).resolve().parent / "data"


class FakeTok:
    """Character-level stand-in for a real tokenizer (no downloads needed)."""
    eos_token = "<eos>"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


MSGS = [{"role": "system", "content": "S"}, {"role": "user", "content": "facts"}, {"role": "assistant", "content": '{"a":1}'}]


class SFTUtilsTest(unittest.TestCase):
    def test_prompt_is_masked_and_target_is_learned(self):
        tok = FakeTok()
        ex = build_example(tok, MSGS, 500)
        n = ex["n_prompt"]
        self.assertTrue(all(l == IGNORE for l in ex["labels"][:n]))          # prompt: no loss
        self.assertEqual(ex["labels"][n:], ex["input_ids"][n:])              # report: loss on every token
        self.assertEqual(tok.decode(ex["labels"][n:]), '{"a":1}<eos>')       # ends with eos = learns to stop
        self.assertTrue(tok.decode(ex["input_ids"][:n]).endswith("<assistant>"))

    def test_too_long_raises_instead_of_truncating(self):
        with self.assertRaises(ValueError):
            build_example(FakeTok(), MSGS, 10)

    def test_collate_pads_inputs_labels_and_mask(self):
        a = {"input_ids": [1, 2, 3], "labels": [IGNORE, 2, 3]}
        b = {"input_ids": [4, 5], "labels": [IGNORE, 5]}
        out = collate([a, b], pad_id=0)
        self.assertEqual(out["input_ids"], [[1, 2, 3], [4, 5, 0]])
        self.assertEqual(out["attention_mask"], [[1, 1, 1], [1, 1, 0]])
        self.assertEqual(out["labels"][1], [IGNORE, 5, IGNORE])

    def test_parse_report(self):
        self.assertEqual(parse_report(' {"a": 1} '), {"a": 1})
        self.assertIsNone(parse_report("Sure! Here is the report"))
        self.assertIsNone(parse_report("[1, 2]"))

    def test_every_real_example_builds_and_target_is_the_json(self):
        tok = FakeTok()
        for split in ("train", "val", "test", "edge"):
            for row in load_jsonl(DATA / f"{split}.jsonl"):
                ex = build_example(tok, row["messages"], 100_000)
                target = tok.decode([t for t in ex["labels"] if t != IGNORE])
                self.assertTrue(target.endswith("<eos>"))
                self.assertEqual(set(json.loads(target[:-5])), {"screeningSummary", "patientExplanation"})


if __name__ == "__main__":
    unittest.main()
