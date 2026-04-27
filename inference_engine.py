"""
inference_engine.py — Model loading, tokenization, device mapping,
and extraction of choice-token probabilities for MMLU evaluation.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# Pythia models use these exact strings for the answer letters.
# The leading space is critical — the tokeniser encodes " A" differently from "A".
_CHOICE_TOKENS_WITH_SPACE = [" A", " B", " C", " D"]
_CHOICE_LETTERS = ["A", "B", "C", "D"]

# Map from canonical model-size tag to HuggingFace repo name
MODEL_REGISTRY: dict[str, str] = {
    "70m":  "EleutherAI/pythia-70m-deduped",
    "160m": "EleutherAI/pythia-160m-deduped",
    "410m": "EleutherAI/pythia-410m-deduped",
    "1.4b": "EleutherAI/pythia-1.4b-deduped",
    "2.8b": "EleutherAI/pythia-2.8b-deduped",
}

# Rough parameter counts for the X-axis of scaling plots
PARAM_COUNTS: dict[str, int] = {
    "70m":  70_000_000,
    "160m": 160_000_000,
    "410m": 410_000_000,
    "1.4b": 1_400_000_000,
    "2.8b": 2_800_000_000,
}


def _best_device() -> torch.device:
    """Pick the best available accelerator."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class InferenceEngine:
    """Loads a single Pythia model and extracts choice probabilities."""

    def __init__(self, model_tag: str) -> None:
        if model_tag not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model tag '{model_tag}'. "
                f"Choose from: {list(MODEL_REGISTRY.keys())}"
            )

        self.model_tag = model_tag
        self.repo_id = MODEL_REGISTRY[model_tag]
        self.device = _best_device()

        # Use float16 on GPU for memory efficiency, float32 on CPU
        self._dtype = torch.float16 if self.device.type in ("cuda", "mps") else torch.float32

        print(f"[InferenceEngine] Loading {self.repo_id} on {self.device} ({self._dtype})…")

        self.tokenizer = AutoTokenizer.from_pretrained(self.repo_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.repo_id,
            torch_dtype=self._dtype,
            device_map=None,            # manual placement
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.model.eval()

        # Pre-resolve token IDs for the four answer choices
        self._choice_token_ids: list[int] = []
        for tok_str in _CHOICE_TOKENS_WITH_SPACE:
            ids = self.tokenizer.encode(tok_str, add_special_tokens=False)
            # Take the last token in case the tokeniser splits " A" into [" ", "A"]
            self._choice_token_ids.append(ids[-1])

    # ---- public API -------------------------------------------------------

    @torch.no_grad()
    def get_choice_probabilities(self, prompt: str) -> dict:
        """
        Run a forward pass and return softmax probabilities for A/B/C/D.

        Returns
        -------
        dict with keys:
            "probs"     : list[float]  — [p_A, p_B, p_C, p_D]
            "predicted" : str          — letter with highest probability
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)

        # Logits for the *last* position → next-token prediction
        last_logits = outputs.logits[0, -1, :]  # shape: (vocab_size,)

        # Slice out only the four answer-token logits
        choice_logits = last_logits[self._choice_token_ids].float()  # upcast for stable softmax
        choice_probs = torch.softmax(choice_logits, dim=0).tolist()

        predicted_idx = choice_probs.index(max(choice_probs))

        return {
            "probs": choice_probs,
            "predicted": _CHOICE_LETTERS[predicted_idx],
        }

    def unload(self) -> None:
        """Free GPU/CPU memory held by the model."""
        del self.model
        del self.tokenizer
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[InferenceEngine] Unloaded {self.repo_id}.")
