"""Helpers for supervised fine-tuning (SFT). Pure Python: no torch, so the
logic can be unit-tested anywhere. The Colab notebook embeds this exact file.

Core idea: the model is trained on ONE long token sequence
    [ system + facts prompt ][ ideal report ]
but we only want it to learn the report. So the labels for the prompt part are
set to -100, which the loss function ignores. Only report tokens get graded.
"""
from __future__ import annotations

import json

IGNORE = -100  # PyTorch cross-entropy skips label positions with this value


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_example(tokenizer, messages: list[dict], max_len: int) -> dict:
    """messages = [system, user, assistant]. Returns token ids + labels.

    The prompt is rendered with the model's own chat template and
    add_generation_prompt=True, so training sees exactly the text that
    generation will start from at inference time."""
    prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    target_text = messages[-1]["content"] + tokenizer.eos_token   # eos teaches the model WHEN TO STOP
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]
    ids = prompt_ids + target_ids
    if len(ids) > max_len:
        # Never truncate silently: a cut-off report teaches the model broken JSON.
        raise ValueError(f"example has {len(ids)} tokens, over MAX_LEN={max_len}")
    return {"input_ids": ids, "labels": [IGNORE] * len(prompt_ids) + target_ids, "n_prompt": len(prompt_ids)}


def collate(batch: list[dict], pad_id: int) -> dict:
    """Right-pad to the longest example. Padding gets attention_mask 0 and label -100."""
    longest = max(len(b["input_ids"]) for b in batch)
    ids, labels, mask = [], [], []
    for b in batch:
        pad = longest - len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * pad)
        labels.append(b["labels"] + [IGNORE] * pad)
        mask.append([1] * len(b["input_ids"]) + [0] * pad)
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def parse_report(text: str):
    """Model output -> dict, or None if it isn't valid JSON."""
    try:
        obj = json.loads(text.strip())
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None
