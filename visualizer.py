"""
visualizer.py — Generates the 1×2 scaling-curve comparison plot.

Left panel:  Exact Match (discontinuous metric) — shows the "emergent cliff"
Right panel: Normalised Brier Score (continuous metric) — shows smooth improvement
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_scaling_curves(csv_path: str, output_path: str) -> None:
    """
    Read results.csv and produce a 1×2 subplot PNG.

    Parameters
    ----------
    csv_path   : Path to the results CSV (must have Param_Count,
                 Discontinuous_Score, Continuous_Score columns).
    output_path: Where to save the resulting PNG.
    """
    df = pd.read_csv(csv_path)
    df = df.sort_values("Param_Count")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=False)
    fig.suptitle(
        '"Are Emergent Abilities of Large Language Models a Mirage?"',
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )

    # ---- Left: Discontinuous (Exact Match) --------------------------------
    ax_left: plt.Axes = axes[0]
    ax_left.plot(
        df["Param_Count"],
        df["Discontinuous_Score"],
        marker="o",
        linewidth=2,
        color="#e74c3c",
        label="Exact Match",
    )
    ax_left.set_xscale("log")
    ax_left.set_xlabel("Parameter Count (log scale)", fontsize=11)
    ax_left.set_ylabel("Exact Match Accuracy", fontsize=11)
    ax_left.set_title("Discontinuous Metric\n(appears emergent)", fontsize=11)
    ax_left.set_ylim(-0.02, 1.02)
    ax_left.grid(True, alpha=0.3)
    ax_left.legend(fontsize=10)

    # Annotate model sizes
    for _, row in df.iterrows():
        ax_left.annotate(
            row["Model_Size"],
            (row["Param_Count"], row["Discontinuous_Score"]),
            textcoords="offset points",
            xytext=(0, 10),
            fontsize=8,
            ha="center",
            color="#555",
        )

    # ---- Right: Continuous (Normalised Brier) ------------------------------
    ax_right: plt.Axes = axes[1]
    ax_right.plot(
        df["Param_Count"],
        df["Continuous_Score"],
        marker="s",
        linewidth=2,
        color="#2ecc71",
        label="Normalised Brier Score",
    )
    ax_right.set_xscale("log")
    ax_right.set_xlabel("Parameter Count (log scale)", fontsize=11)
    ax_right.set_ylabel("Normalised Brier Score (higher = better)", fontsize=11)
    ax_right.set_title("Continuous Metric\n(smooth, predictable improvement)", fontsize=11)
    ax_right.set_ylim(-0.02, 1.02)
    ax_right.grid(True, alpha=0.3)
    ax_right.legend(fontsize=10)

    for _, row in df.iterrows():
        ax_right.annotate(
            row["Model_Size"],
            (row["Param_Count"], row["Continuous_Score"]),
            textcoords="offset points",
            xytext=(0, 10),
            fontsize=8,
            ha="center",
            color="#555",
        )

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Plot saved to {output_path}")
