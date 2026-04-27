"""
main.py — CLI entry point for the Emergent Abilities evaluation pipeline.

Usage:
    python main.py                              # full sweep (all 5 models, 300 samples)
    python main.py --models 70m 160m --max-samples 50   # quick test
"""

from __future__ import annotations

import argparse
import sys

from data_loader import MMLUDataLoader
from evaluator import Evaluator
from inference_engine import MODEL_REGISTRY
from visualizer import plot_scaling_curves


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Pythia models on MMLU to study emergent abilities."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_REGISTRY.keys()),
        choices=list(MODEL_REGISTRY.keys()),
        help="Model size tags to evaluate (default: all five).",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="high_school_computer_science",
        help="MMLU subset/task name (default: high_school_computer_science).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=300,
        help="Max number of evaluation samples (default: 300).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directory for result artifacts (default: output/).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    # 1. Load dataset
    print(f"\n{'='*60}")
    print(f"  Emergent Abilities Evaluation Pipeline")
    print(f"  Task:    {args.task}")
    print(f"  Models:  {args.models}")
    print(f"  Samples: {args.max_samples}")
    print(f"  Output:  {args.output_dir}/")
    print(f"{'='*60}\n")

    loader = MMLUDataLoader(task=args.task, max_samples=args.max_samples)
    samples = loader.load()
    print(f"Loaded {len(samples)} samples from cais/mmlu ({args.task}).\n")

    # 2. Evaluate all models
    evaluator = Evaluator(
        model_tags=args.models,
        samples=samples,
        output_dir=args.output_dir,
    )
    results_df = evaluator.run()

    # 3. Generate plots (only if ≥2 models for a meaningful curve)
    csv_path = f"{args.output_dir}/results.csv"
    plot_path = f"{args.output_dir}/scaling_plots.png"

    if len(args.models) >= 2:
        plot_scaling_curves(csv_path, plot_path)
    else:
        print("⚠ Skipping plot generation (need ≥2 models for a scaling curve).")

    # 4. Summary
    print(f"\n{'='*60}")
    print("  Pipeline complete! Output artifacts:")
    print(f"    • {csv_path}")
    if len(args.models) >= 2:
        print(f"    • {plot_path}")
    print(f"    • {args.output_dir}/error_analysis_cases.json")
    print(f"{'='*60}\n")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
