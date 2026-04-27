"""
data_loader.py — Fetches and formats the MMLU dataset from Hugging Face
into a standardized multiple-choice prompt format.
"""

from __future__ import annotations

from dataclasses import dataclass
from datasets import load_dataset


CHOICE_LETTERS = ["A", "B", "C", "D"]


@dataclass
class MMLUSample:
    """A single formatted MMLU question."""
    prompt: str
    choices: list[str]
    answer_index: int
    answer_letter: str
    subject: str


class MMLUDataLoader:
    """Loads and formats MMLU data for evaluation."""

    def __init__(self, task: str = "high_school_computer_science", max_samples: int = 300) -> None:
        self.task = task
        self.max_samples = max_samples

    # --- public -----------------------------------------------------------

    def load(self) -> list[MMLUSample]:
        """Download the dataset and return formatted samples."""
        ds = load_dataset("cais/mmlu", self.task, split="test", trust_remote_code=True)
        samples: list[MMLUSample] = []
        for i, row in enumerate(ds):
            if i >= self.max_samples:
                break
            samples.append(self._format(row))
        return samples

    # --- private ----------------------------------------------------------

    def _format(self, row: dict) -> MMLUSample:
        """Convert a raw HuggingFace row into an MMLUSample."""
        question: str = row["question"]
        choices: list[str] = row["choices"]
        answer_index: int = int(row["answer"])

        # Build a clean zero-shot prompt
        prompt = self._build_prompt(question, choices)

        return MMLUSample(
            prompt=prompt,
            choices=choices,
            answer_index=answer_index,
            answer_letter=CHOICE_LETTERS[answer_index],
            subject=self.task,
        )

    @staticmethod
    def _build_prompt(question: str, choices: list[str]) -> str:
        """Create a standardised multiple-choice prompt string."""
        lines = [
            "The following is a multiple choice question. Answer with the letter of the correct choice (A, B, C, or D).\n",
            f"Question: {question}\n",
        ]
        for letter, choice in zip(CHOICE_LETTERS, choices):
            lines.append(f"{letter}. {choice}")
        lines.append("\nAnswer:")
        return "\n".join(lines)
