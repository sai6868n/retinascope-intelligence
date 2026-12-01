"""Optional local LLM client. OFF unless explicitly enabled by environment:

    RETINASCOPE_LLM=local
    RETINASCOPE_LLM_ADAPTER_DIR=<folder of the unzipped LoRA adapter>   (required)
    RETINASCOPE_LLM_BASE_MODEL=Qwen/Qwen2.5-1.5B-Instruct               (must match training)
    RETINASCOPE_LLM_MAX_NEW_TOKENS=900

Runs entirely on this machine: patient facts never leave the server. torch,
transformers and peft are imported only when the model is first used, so the
app starts (and works from the template) without them. The model loads on the
first review request, which can take a while.
"""
from __future__ import annotations

import logging
import os
import threading

logger = logging.getLogger("retinascope.llm")


class LocalHFClient:
    def __init__(self, base_model: str, adapter_dir: str, max_new_tokens: int = 900):
        self.base_model, self.adapter_dir, self.max_new_tokens = base_model, adapter_dir, max_new_tokens
        self._lock = threading.Lock()
        self._tok = self._model = None
        self._device = "cpu"

    def _load(self):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self._device == "cuda" else torch.float32
        self._tok = AutoTokenizer.from_pretrained(self.base_model)
        try:
            base = AutoModelForCausalLM.from_pretrained(self.base_model, dtype=dtype)
        except TypeError:  # older transformers
            base = AutoModelForCausalLM.from_pretrained(self.base_model, torch_dtype=dtype)
        self._model = PeftModel.from_pretrained(base, self.adapter_dir).to(self._device).eval()
        logger.info("LLM loaded on %s", self._device)

    def generate(self, messages: list[dict]) -> str:
        import torch

        with self._lock:  # one model, one request at a time
            if self._model is None:
                self._load()
            prompt = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            enc = self._tok(prompt, return_tensors="pt", add_special_tokens=False).to(self._device)
            with torch.inference_mode():
                out = self._model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                           pad_token_id=self._tok.pad_token_id or self._tok.eos_token_id)
            return self._tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)


def get_llm_client():
    mode = os.environ.get("RETINASCOPE_LLM", "off").strip().lower()
    if mode in ("", "off", "none", "0", "false"):
        return None
    if mode != "local":
        raise ValueError(f"RETINASCOPE_LLM must be 'off' or 'local', got {mode!r}")
    adapter = os.environ.get("RETINASCOPE_LLM_ADAPTER_DIR")
    if not adapter or not os.path.isdir(adapter):
        # Fail at startup, not on the first patient: a half-configured LLM should be loud.
        raise ValueError("RETINASCOPE_LLM=local needs RETINASCOPE_LLM_ADAPTER_DIR pointing at the unzipped adapter folder")
    return LocalHFClient(os.environ.get("RETINASCOPE_LLM_BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"), adapter,
                         int(os.environ.get("RETINASCOPE_LLM_MAX_NEW_TOKENS", "900")))
