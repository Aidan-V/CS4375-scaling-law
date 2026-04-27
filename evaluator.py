"""
evaluator.py — Orchestration loop that runs every model across the dataset,
computes metrics, logs timing, and produces result artifacts.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from data_loader import MMLUSample
from inference_engine import InferenceEngine, PARAM_COUNTS
from metrics import exact_match, normalised_brier


@dataclass
class _SampleResult:
    """Per-sample result record used internally."""
    question_idx: int
    prompt_snippet: str
    ground_truth: str
    predicted: str
    probs: list[float]
    correct_prob: float
    em: float
    norm_brier: float


class Evaluator:
    """Run the full evaluation sweep across model sizes."""

    def __init__(
        self,
        model_tags: list[str],
        samples: list[MMLUSample],
        output_dir: str = "output",
    ) -> None:
        self.model_tags = model_tags
        self.samples = samples
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Accumulate per-model aggregate rows
        self._results_rows: list[dict] = []
        # Accumulate per-sample results keyed by model tag
        self._per_sample: dict[str, list[_SampleResult]] = {}

    # ---- public API -------------------------------------------------------

    def run(self) -> pd.DataFrame:
        """Execute evaluation for every model and return the results DataFrame."""
        for tag in self.model_tags:
            self._evaluate_model(tag)

        df = pd.DataFrame(self._results_rows)
        csv_path = self.output_dir / "results.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n✓ Results saved to {csv_path}")

        self._write_error_analysis()
        return df

    # ---- private ----------------------------------------------------------

    def _evaluate_model(self, model_tag: str) -> None:
        """Load one model, score every sample, record aggregate metrics."""
        engine = InferenceEngine(model_tag)

        sample_results: list[_SampleResult] = []
        total_tokens = 0
        start_time = time.perf_counter()

        for idx, sample in enumerate(tqdm(self.samples, desc=f"Evaluating {model_tag}")):
            result = engine.get_choice_probabilities(sample.prompt)

            probs: list[float] = result["probs"]
            predicted: str = result["predicted"]
            correct_prob = probs[sample.answer_index]

            em = exact_match(predicted, sample.answer_letter)
            nb = normalised_brier(probs, sample.answer_index)

            # Rough token count for throughput (input tokens only)
            total_tokens += len(engine.tokenizer.encode(sample.prompt, add_special_tokens=False))

            sample_results.append(
                _SampleResult(
                    question_idx=idx,
                    prompt_snippet=sample.prompt[:120],
                    ground_truth=sample.answer_letter,
                    predicted=predicted,
                    probs=probs,
                    correct_prob=correct_prob,
                    em=em,
                    norm_brier=nb,
                )
            )

        elapsed = time.perf_counter() - start_time
        tokens_per_sec = total_tokens / elapsed if elapsed > 0 else 0.0

        avg_em = sum(r.em for r in sample_results) / len(sample_results)
        avg_nb = sum(r.norm_brier for r in sample_results) / len(sample_results)

        self._results_rows.append(
            {
                "Model_Size": model_tag,
                "Param_Count": PARAM_COUNTS[model_tag],
                "Task": self.samples[0].subject,
                "Discontinuous_Score": round(avg_em, 4),
                "Continuous_Score": round(avg_nb, 4),
                "Inference_Tokens_Per_Sec": round(tokens_per_sec, 1),
            }
        )
        self._per_sample[model_tag] = sample_results

        engine.unload()
        print(
            f"  → {model_tag}: EM={avg_em:.3f}  NormBrier={avg_nb:.3f}  "
            f"tok/s={tokens_per_sec:.0f}  ({elapsed:.1f}s)"
        )

    def _write_error_analysis(self) -> None:
        """
        Find cases where a small model (70m) had near-chance probability on the
        correct answer but a mid-size model (410m) assigned significantly higher
        probability while still failing Exact Match.
        """
        small_tag = "70m"
        mid_tag = "410m"

        if small_tag not in self._per_sample or mid_tag not in self._per_sample:
            # Fall back to the two smallest evaluated models
            tags = list(self._per_sample.keys())
            if len(tags) < 2:
                print("⚠ Skipping error analysis (need ≥2 models).")
                # Write empty file so the artifact still exists
                out_path = self.output_dir / "error_analysis_cases.json"
                out_path.write_text("[]", encoding="utf-8")
                return
            small_tag, mid_tag = tags[0], tags[1]

        small_results = self._per_sample[small_tag]
        mid_results = self._per_sample[mid_tag]

        cases: list[dict] = []
        for s, m in zip(small_results, mid_results):
            # Small model ≈ chance, mid model improved but still wrong by EM
            if s.correct_prob < 0.35 and m.correct_prob > s.correct_prob + 0.10 and m.em == 0.0:
                cases.append(
                    {
                        "question_idx": s.question_idx,
                        "prompt_snippet": s.prompt_snippet,
                        "ground_truth": s.ground_truth,
                        f"{small_tag}_predicted": s.predicted,
                        f"{small_tag}_correct_prob": round(s.correct_prob, 4),
                        f"{small_tag}_probs": [round(p, 4) for p in s.probs],
                        f"{mid_tag}_predicted": m.predicted,
                        f"{mid_tag}_correct_prob": round(m.correct_prob, 4),
                        f"{mid_tag}_probs": [round(p, 4) for p in m.probs],
                        "probability_improvement": round(m.correct_prob - s.correct_prob, 4),
                    }
                )

        out_path = self.output_dir / "error_analysis_cases.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(cases, f, indent=2, ensure_ascii=False)

        print(f"✓ Error analysis: {len(cases)} cases saved to {out_path}")
