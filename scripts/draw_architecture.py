"""Render the project architecture as a PNG diagram.

Run:
    python scripts/draw_architecture.py

Output: docs/architecture.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "docs" / "architecture.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

COLORS = {
    "data": "#FFE4B5",
    "process": "#B0E0E6",
    "model": "#C8E6C9",
    "report": "#F8BBD0",
    "agent": "#D1C4E9",
    "infra": "#CFD8DC",
}


def box(ax, x, y, w, h, text, color, fontsize=9, bold=False):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.3, edgecolor="#333", facecolor=color,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fontsize,
            fontweight="bold" if bold else "normal", wrap=True)


def section(ax, x, y, w, h, title, color="#F5F5F5"):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.1",
        linewidth=1.5, edgecolor="#555", facecolor=color, linestyle="--", alpha=0.35,
    )
    ax.add_patch(patch)
    ax.text(x + 0.1, y + h - 0.18, title, ha="left", va="top",
            fontsize=10, fontweight="bold", color="#333")


def arrow(ax, x1, y1, x2, y2, style="->", color="#444", lw=1.3, dashed=False):
    linestyle = "dashed" if dashed else "solid"
    ap = FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
        color=color, lw=lw, linestyle=linestyle,
    )
    ax.add_patch(ap)


fig, ax = plt.subplots(figsize=(17, 13))
ax.set_xlim(0, 17)
ax.set_ylim(0, 13)
ax.axis("off")
ax.set_title("EGT309 — Predictive Maintenance System Architecture",
             fontsize=15, fontweight="bold", pad=15)

# =========================================================
# USER / RAW DATA
# =========================================================
box(ax, 0.3, 12.0, 2.0, 0.6, "User / CLI", COLORS["agent"], bold=True)
box(ax, 0.3, 11.1, 2.6, 0.7,
    "data/proj_machine_readings.csv\n100,000 rows · 50 machines",
    COLORS["data"])

# =========================================================
# STAGE 1: PREPARE
# =========================================================
section(ax, 3.2, 10.0, 6.3, 2.5, "Stage 1: Data Preparation  (python -m src.prepare_data)")
box(ax, 3.5, 11.2, 1.7, 0.9, "ingest.py\nSchema +\ntype checks", COLORS["process"], fontsize=8)
box(ax, 5.5, 11.2, 1.7, 0.9, "prepare_data.py\nStratified 80/20\nseed=42", COLORS["process"], fontsize=8)
box(ax, 7.5, 10.4, 1.8, 1.7,
    "features.py\n• abs(vibration)\n• impute temp\n• temp_above_90\n• vib_above_80",
    COLORS["process"], fontsize=8)
arrow(ax, 5.2, 11.65, 5.5, 11.65)
arrow(ax, 7.2, 11.65, 7.5, 11.5)

# Prepared data output
box(ax, 10.2, 11.0, 2.3, 1.0,
    "data/prepared/sensor/\ntrain.csv  ·  test.csv", COLORS["data"], fontsize=9)
arrow(ax, 9.3, 11.25, 10.2, 11.5)

# Raw data -> Stage 1
arrow(ax, 2.9, 11.45, 3.5, 11.65)

# =========================================================
# STAGE 2: TRAIN
# =========================================================
section(ax, 0.3, 6.6, 9.2, 3.0, "Stage 2: Training  (python -m src.train)")
box(ax, 0.6, 8.6, 1.9, 0.7, "config.yaml\n+ --set overrides", COLORS["infra"], fontsize=8)
box(ax, 2.8, 8.6, 1.9, 0.7, "model_factory.py\nbuild_pipeline()", COLORS["process"], fontsize=8)
box(ax, 5.0, 8.3, 2.3, 1.1,
    "train.py\nRandomizedSearchCV\n5-fold CV · PR-AUC", COLORS["process"], fontsize=8)
arrow(ax, 2.5, 8.95, 2.8, 8.95)
arrow(ax, 4.7, 8.95, 5.0, 8.85)

# Models
box(ax, 0.6, 7.1, 2.0, 1.0,
    "Logistic Regression\nC ∈ {0.001..10}\nscaled, balanced", COLORS["model"], fontsize=8)
box(ax, 2.9, 7.1, 2.0, 1.0,
    "Random Forest\nmax_depth\nmin_samples_leaf\nmax_features", COLORS["model"], fontsize=8)
box(ax, 5.2, 7.1, 2.0, 1.0,
    "HistGradientBoost\nlearning_rate\nmax_leaf_nodes\nl2_reg", COLORS["model"], fontsize=8)
arrow(ax, 6.0, 8.3, 1.6, 8.1)  # train -> LR
arrow(ax, 6.1, 8.3, 3.9, 8.1)  # train -> RF
arrow(ax, 6.2, 8.3, 6.2, 8.1)  # train -> GB

# Prepared data -> train
arrow(ax, 11.3, 11.0, 6.1, 9.4, dashed=True)

# Models output
box(ax, 10.2, 8.0, 2.8, 1.5,
    "saved_model/sensor/\n• logistic_regression.joblib\n• random_forest.joblib\n• hist_gradient_boosting.joblib\n• training_summary.json",
    COLORS["data"], fontsize=8)
arrow(ax, 7.2, 7.6, 10.2, 8.2)

# =========================================================
# STAGE 3: EVALUATE
# =========================================================
section(ax, 0.3, 3.3, 9.2, 2.9, "Stage 3: Evaluation  (python -m src.evaluate)")
box(ax, 0.6, 5.0, 2.3, 1.0,
    "evaluate.py\npredict_proba\nthreshold=0.35\nconfusion matrix", COLORS["process"], fontsize=8)
box(ax, 3.2, 5.0, 2.3, 1.0,
    "Permutation\nImportance\n5 repeats · PR-AUC", COLORS["process"], fontsize=8)
box(ax, 5.8, 5.0, 2.3, 1.0,
    "plots.py\nmatplotlib (Agg)\nPR, CM, importance", COLORS["process"], fontsize=8)
arrow(ax, 2.9, 5.5, 3.2, 5.5)
arrow(ax, 5.5, 5.5, 5.8, 5.5)

# Data flows into evaluate
arrow(ax, 11.3, 11.0, 1.7, 6.0, dashed=True)   # test.csv
arrow(ax, 11.0, 8.0, 1.7, 6.0, dashed=True)    # models

# Reports output
box(ax, 10.2, 4.3, 3.0, 2.4,
    "reports/sensor/\n• metrics.csv / .json\n• feature_importance.csv\n• confusion_matrices.png\n• precision_recall_curves.png\n• feature_importance.png\n• model_plots/",
    COLORS["report"], fontsize=8)
arrow(ax, 8.1, 5.5, 10.2, 5.5)

# =========================================================
# STAGE 4: AGENT
# =========================================================
section(ax, 0.3, 0.2, 13.0, 2.9, "Stage 4: LLM Agent  (python -m agent  — chat | ask | run | results)")
box(ax, 0.6, 1.8, 2.0, 0.9, "__main__.py\nCLI dispatcher", COLORS["process"], fontsize=8)
box(ax, 2.9, 1.8, 2.3, 0.9,
    "pipeline_tools.py\nPipelineRunner\n(subprocess)", COLORS["process"], fontsize=8)
box(ax, 5.5, 1.8, 2.6, 0.9,
    "llm_tools.py\nrun_pipeline · get_results\nread_file · search_code",
    COLORS["process"], fontsize=8)
arrow(ax, 2.6, 2.25, 2.9, 2.25)
arrow(ax, 5.2, 2.25, 5.5, 2.25)

# LLM backends
box(ax, 8.4, 2.0, 2.3, 1.0,
    "ollama_agent.py\nqwen3:4b (local)\nlocalhost:11434", COLORS["agent"], fontsize=8)
box(ax, 10.9, 2.0, 2.3, 1.0,
    "claude_agent.py\nclaude-opus-5-5\n(Anthropic API)", COLORS["agent"], fontsize=8)
arrow(ax, 8.1, 2.4, 8.4, 2.4)
arrow(ax, 8.1, 2.4, 10.9, 2.4)
arrow(ax, 10.7, 2.5, 10.9, 2.5, dashed=True)  # fallback
ax.text(10.8, 2.75, "fallback", fontsize=7, color="#666", style="italic")

# Agent spawns pipeline stages
arrow(ax, 4.0, 2.7, 6.5, 6.2, dashed=True, color="#888")
arrow(ax, 4.0, 2.7, 3.8, 6.2, dashed=True, color="#888")
arrow(ax, 4.0, 2.7, 7.0, 10.0, dashed=True, color="#888")

# User -> CLI (dashed long)
arrow(ax, 1.3, 12.0, 1.3, 2.7, color="#888", dashed=True)

# =========================================================
# INFRASTRUCTURE box
# =========================================================
section(ax, 13.6, 7.5, 3.2, 4.8, "Docker Compose", color="#ECEFF1")
box(ax, 13.8, 11.4, 2.8, 0.6, "prepare", COLORS["infra"], fontsize=8)
box(ax, 13.8, 10.65, 2.8, 0.6, "train", COLORS["infra"], fontsize=8)
box(ax, 13.8, 9.9, 2.8, 0.6, "evaluate", COLORS["infra"], fontsize=8)
box(ax, 13.8, 9.0, 2.8, 0.6, "agent (profile)", COLORS["infra"], fontsize=8)
box(ax, 13.8, 8.25, 2.8, 0.6, "notebook (dev)", COLORS["infra"], fontsize=8)
arrow(ax, 15.2, 11.4, 15.2, 11.25)
arrow(ax, 15.2, 10.65, 15.2, 10.5)
arrow(ax, 15.2, 9.9, 15.2, 9.6)

# =========================================================
# LEGEND
# =========================================================
legend_items = [
    ("Raw / Prepared data", COLORS["data"]),
    ("Process / Script", COLORS["process"]),
    ("Model", COLORS["model"]),
    ("Report / Output", COLORS["report"]),
    ("LLM Agent / User", COLORS["agent"]),
    ("Config / Infra", COLORS["infra"]),
]
handles = [mpatches.Patch(facecolor=c, edgecolor="#333", label=l) for l, c in legend_items]
ax.legend(handles=handles, loc="lower right", fontsize=9, frameon=True,
          bbox_to_anchor=(0.995, 0.005))

plt.tight_layout()
plt.savefig(OUT, dpi=160, bbox_inches="tight")
plt.close(fig)
print(f"Wrote {OUT}")
