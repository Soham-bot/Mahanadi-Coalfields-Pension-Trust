"""Generate all 8 report-quality figures (300 dpi) for Case Study 120 (Step 12).

Figures 1-4 and 8 reflect Case Study 120 data / monitoring plan (n = 400).
Figures 5-7 reflect the Part B synthetic academic demonstration (n = 30).
All values are loaded directly from Part A / Part B code and CSV/JSON outputs.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from part_a_analysis.analysis import simulate_what_if
from part_a_analysis.data import OUTPUTS_FIGURES_DIR, OUTPUTS_TABLES_DIR, PROJECT_ROOT, TABLE_140_1, TABLE_140_2

PART_B_RESULTS_DIR = PROJECT_ROOT / "part_b_demo" / "results"

# Consistent muted academic palette
PALETTE = {
    "navy": "#1F3A5F",
    "steel": "#3B6998",
    "teal": "#2E8B78",
    "amber": "#C98A2C",
    "coral": "#B84A39",
    "slate": "#5B6770",
    "light_bg": "#F4F6F9",
    "border": "#CBD5E1",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": PALETTE["slate"],
            "axes.linewidth": 0.8,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def _draw_2x2_heatmap(
    ax: plt.Axes,
    matrix: np.ndarray,
    total_n: float,
    title: str,
    subtitle: str,
    is_float: bool = False,
) -> None:
    """Render a clean annotated 2x2 heatmap with row/column totals."""
    # Semantic colour intensity: diagonal good, off-diagonal warning
    color_grid = np.array(
        [
            [0.85, 0.25],  # F&C (good), F&I (danger)
            [0.45, 0.35],  # U&C (warn), U&I (bad)
        ]
    )
    cmap_colors = np.zeros((2, 2, 3))
    cmap_colors[0, 0] = [0.84, 0.93, 0.89]  # soft green (F&C)
    cmap_colors[0, 1] = [0.97, 0.84, 0.82]  # soft coral (F&I)
    cmap_colors[1, 0] = [0.99, 0.93, 0.80]  # soft amber (U&C)
    cmap_colors[1, 1] = [0.91, 0.92, 0.94]  # muted slate (U&I)
    del color_grid

    ax.imshow(cmap_colors, aspect="auto")
    row_labels = ["Faithful", "Unfaithful"]
    col_labels = ["Correct", "Incorrect"]

    for r in range(2):
        for c in range(2):
            val = matrix[r, c]
            pct = (val / total_n) * 100.0 if total_n else 0.0
            val_str = f"{val:.1f}" if (is_float and val % 1 != 0) else f"{int(round(val))}"
            ax.text(
                c,
                r,
                f"{val_str}\n({pct:.2f}%)",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="#1E293B",
            )

    # Row totals on right
    for r in range(2):
        rtot = matrix[r, 0] + matrix[r, 1]
        rtot_str = f"{rtot:.1f}" if (is_float and rtot % 1 != 0) else f"{int(round(rtot))}"
        ax.text(1.62, r, f"Row:\n{rtot_str}", ha="left", va="center", fontsize=9, fontweight="bold", color=PALETTE["navy"])

    # Column totals below
    for c in range(2):
        ctot = matrix[0, c] + matrix[1, c]
        ctot_str = f"{ctot:.1f}" if (is_float and ctot % 1 != 0) else f"{int(round(ctot))}"
        ax.text(c, 1.62, f"Col: {ctot_str}", ha="center", va="top", fontsize=9, fontweight="bold", color=PALETTE["navy"])

    ax.set_xticks([0, 1])
    ax.set_xticklabels(col_labels, fontweight="bold")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(row_labels, fontweight="bold")
    ax.set_xlim(-0.5, 1.95)
    ax.set_ylim(1.85, -0.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color="white", linewidth=2.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_title(f"{title}\n{subtitle}", pad=10, fontsize=11)


def fig1_baseline_heatmap() -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    mat = np.array(
        [
            [TABLE_140_1["Faithful"]["Correct"], TABLE_140_1["Faithful"]["Incorrect"]],
            [TABLE_140_1["Unfaithful"]["Correct"], TABLE_140_1["Unfaithful"]["Incorrect"]],
        ],
        dtype=float,
    )
    _draw_2x2_heatmap(
        ax,
        mat,
        400.0,
        "Baseline Faithfulness vs. Correctness (Case Study 120)",
        "Case Study Dataset (n = 400 answers)",
        is_float=False,
    )
    out = OUTPUTS_FIGURES_DIR / "fig1_baseline_heatmap.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig2_causes_bar() -> Path:
    causes = list(TABLE_140_2)
    labels = [c.cause for c in causes]
    counts = [c.count for c in causes]
    colors = [PALETTE["coral"] if c.cell == "Faithful but incorrect" else PALETTE["amber"] for c in causes]

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    y = np.arange(len(causes))
    bars = ax.barh(y, counts, color=colors, height=0.58)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Investigated Answers")
    ax.set_xlim(0, 31)
    ax.set_title("Off-Diagonal Failure Causes Grouped by Quadrant\nCase Study 120 Dataset (89 Investigated Answers)", pad=28)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, count, c in zip(bars, counts, causes):
        denom = 58 if c.cell == "Faithful but incorrect" else 31
        pct = (count / denom) * 100.0
        ax.text(count + 0.45, bar.get_y() + bar.get_height() / 2, f"{count} ({pct:.2f}% of cell)", va="center", fontsize=9)

    legend_handles = [
        mpatches.Patch(color=PALETTE["coral"], label="Faithful but incorrect (n = 58)"),
        mpatches.Patch(color=PALETTE["amber"], label="Correct but unfaithful (n = 31)"),
    ]
    ax.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True)
    out = OUTPUTS_FIGURES_DIR / "fig2_causes_bar.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig3_revised_heatmap() -> Path:
    stages = simulate_what_if(filter_fix_pct=80.0, grounding_reduction_pct=50.0)
    final_cells = stages["Stage 2 (Final: Filters + Grounding)"]
    mat = np.array(
        [
            [float(final_cells["fc"]), float(final_cells["fi"])],
            [float(final_cells["uc"]), float(final_cells["ui"])],
        ],
        dtype=float,
    )
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    _draw_2x2_heatmap(
        ax,
        mat,
        400.0,
        "Projected Post-Fix 2 x 2 Matrix (Task 140.4)",
        "Case Study 120 Modelled Estimate (80% Filter Fix, 50% Grounding, n = 400)",
        is_float=True,
    )
    out = OUTPUTS_FIGURES_DIR / "fig3_revised_heatmap.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig4_before_after_rates() -> Path:
    csv_path = OUTPUTS_TABLES_DIR / "task_140_4_before_after.csv"
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    metrics = [r["metric"] for r in rows]
    before_vals = [float(r["baseline_stage0"].rstrip("%")) for r in rows]
    after_vals = [float(r["final_stage2"].rstrip("%")) for r in rows]

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax.bar(x - w / 2, before_vals, width=w, label="Baseline (Stage 0)", color=PALETTE["slate"])
    b2 = ax.bar(x + w / 2, after_vals, width=w, label="Post-Fix Estimate (Stage 2)", color=PALETTE["teal"])
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=12, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Before vs. Projected After Rates (Task 140.4)\nCase Study 120 Dataset (n = 400)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.2f}%", ha="center", fontsize=8)
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.2f}%", ha="center", fontsize=8, fontweight="bold")

    out = OUTPUTS_FIGURES_DIR / "fig4_before_after_rates.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str,
    edgecolor: str = "#334155",
    fontsize: float = 8.0,
) -> None:
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.2,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color="#0F172A", fontweight="bold")


def fig5_system_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(
        "Part B Synthetic Demo Architecture: Baseline vs. Improved Agentic Pipeline",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )

    # Baseline row
    ax.text(0.01, 0.77, "Baseline\n(Naive)", fontsize=9.5, fontweight="bold", color=PALETTE["coral"], va="center")
    _draw_box(ax, 0.13, 0.68, 0.18, 0.18, "Fixed Chunks\n(340 chars)\nNo Version Check", "#FDECEA", PALETTE["coral"])
    _draw_box(ax, 0.35, 0.68, 0.18, 0.18, "Global FAISS\nSearch (k=2)\nNo Scheme Filter", "#FDECEA", PALETTE["coral"])
    _draw_box(ax, 0.57, 0.68, 0.18, 0.18, "Generic Prompt\n(No Exceptions,\nNo Refusal Gate)", "#FDECEA", PALETTE["coral"])
    _draw_box(ax, 0.79, 0.68, 0.19, 0.18, "Unverified Output\n(23.33% Correct,\nOutdated/Incomplete)", "#FDECEA", PALETTE["coral"])

    for x0, x1 in [(0.32, 0.342), (0.54, 0.562), (0.76, 0.782)]:
        ax.annotate("", xy=(x1, 0.77), xytext=(x0, 0.77), arrowprops=dict(arrowstyle="->", lw=1.5, color=PALETTE["coral"]))

    # Improved row
    ax.text(0.01, 0.36, "Improved\n(5 Fixes +\nAgentic Loop)", fontsize=9.0, fontweight="bold", color=PALETTE["teal"], va="center")
    _draw_box(ax, 0.14, 0.25, 0.15, 0.22, "1. Version Control\n+ Whole-Circular\nException Chunks", "#E6F4F1", PALETTE["teal"], fontsize=7.6)
    _draw_box(ax, 0.32, 0.25, 0.15, 0.22, "2. Pre-Search\nScheme Filter &\nGate (sim >= 0.35)", "#E6F4F1", PALETTE["teal"], fontsize=7.6)
    _draw_box(ax, 0.50, 0.25, 0.16, 0.22, "3-4. Grounded\nException Prompt\n+ Refusal Fallback", "#E6F4F1", PALETTE["teal"], fontsize=7.6)
    _draw_box(ax, 0.69, 0.25, 0.14, 0.22, "5. Agentic\nSelf-Check\nVerifier", "#E8EEF5", PALETTE["navy"], fontsize=7.8)
    _draw_box(ax, 0.86, 0.25, 0.12, 0.22, "Verified\nAnswer\nor Refusal", "#E6F4F1", PALETTE["teal"], fontsize=7.8)

    for x0, x1 in [(0.298, 0.312), (0.478, 0.492), (0.668, 0.682), (0.838, 0.852)]:
        ax.annotate("", xy=(x1, 0.36), xytext=(x0, 0.36), arrowprops=dict(arrowstyle="->", lw=1.5, color=PALETTE["teal"]))

    # Retry feedback arc under self-check loop
    ax.annotate(
        "Retry once with verifier feedback; refuse if check still fails",
        xy=(0.58, 0.24),
        xytext=(0.76, 0.10),
        ha="center",
        fontsize=8.5,
        color=PALETTE["navy"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.22", lw=1.4, color=PALETTE["navy"]),
    )

    out = OUTPUTS_FIGURES_DIR / "fig5_system_architecture.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig6_demo_baseline_vs_improved() -> Path:
    b_sum = json.loads((PART_B_RESULTS_DIR / "baseline_summary.json").read_text(encoding="utf-8"))
    i_sum = json.loads((PART_B_RESULTS_DIR / "improved_summary.json").read_text(encoding="utf-8"))

    b_mat = np.array([[b_sum["matrix"]["fc"], b_sum["matrix"]["fi"]], [b_sum["matrix"]["uc"], b_sum["matrix"]["ui"]]], dtype=float)
    i_mat = np.array([[i_sum["matrix"]["fc"], i_sum["matrix"]["fi"]], [i_sum["matrix"]["uc"], i_sum["matrix"]["ui"]]], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    _draw_2x2_heatmap(
        axes[0],
        b_mat,
        float(b_sum["n"]),
        "Demo Baseline (Naive RAG)",
        "Synthetic Demo Dataset (n = 30 questions)",
        is_float=False,
    )
    _draw_2x2_heatmap(
        axes[1],
        i_mat,
        float(i_sum["n"]),
        "Demo Improved (5 Fixes + Self-Check)",
        "Synthetic Demo Dataset (n = 30 questions)",
        is_float=False,
    )
    fig.suptitle("Part B Synthetic Demo: Baseline vs. Improved 2 x 2 Outcomes", fontsize=12, fontweight="bold", y=1.03)
    out = OUTPUTS_FIGURES_DIR / "fig6_demo_baseline_vs_improved.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig7_ablation_chart() -> Path:
    with (PART_B_RESULTS_DIR / "ablation_summary.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    short_labels = [
        "Stage 0\nBaseline",
        "Stage 1\n+Version",
        "Stage 2\n+Scheme",
        "Stage 3\n+Exceptions",
        "Stage 4\n+Refusal",
        "Stage 5\n+Self-Check",
    ]
    faith = [float(r["faithfulness_rate_pct"].rstrip("%")) for r in rows]
    corr = [float(r["correctness_rate_pct"].rstrip("%")) for r in rows]

    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    x = np.arange(len(rows))
    w = 0.36
    b1 = ax.bar(x - w / 2 - 0.015, faith, width=w, label="Faithfulness Rate (%)", color=PALETTE["steel"])
    b2 = ax.bar(x + w / 2 + 0.015, corr, width=w, label="Correctness Rate (%)", color=PALETTE["teal"])
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Rate (%)")
    ax.set_title("Part B Synthetic Demo: Incremental Ablation Across Fixes (n = 30)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=7.5)
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=7.5, fontweight="bold")

    out = OUTPUTS_FIGURES_DIR / "fig7_ablation_chart.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig8_monthly_evaluation_workflow() -> Path:
    fig, ax = plt.subplots(figsize=(11.2, 4.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(
        "Monthly Dual-Metric Evaluation Workflow (Task 140.5, Case Study 120 Plan)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )

    _draw_box(ax, 0.02, 0.41, 0.18, 0.24, "Production Helpdesk\nTraffic\n(All Monthly Queries)", "#EEF2F7", PALETTE["navy"], fontsize=8.0)
    _draw_box(ax, 0.25, 0.65, 0.22, 0.22, "Track 1 (100% Traffic)\nAutomated Faithfulness\n+ Citation Check", "#E6F4F1", PALETTE["teal"], fontsize=8.0)
    _draw_box(ax, 0.25, 0.18, 0.22, 0.22, "Track 2 (n = 400 Stratified)\nReference-Based Judge\n(Cochran n = 385 -> 400)", "#E8EEF5", PALETTE["steel"], fontsize=8.0)
    _draw_box(ax, 0.53, 0.65, 0.21, 0.22, "Expert Calibration\n(~100 Answers / Month)\nAgreement + Cohen's Kappa", "#FDF3E1", PALETTE["amber"], fontsize=7.8)
    _draw_box(ax, 0.53, 0.18, 0.21, 0.22, "Monthly 2 x 2 Dashboard\nQuadrant Rates, P(C|F),\n& Off-Diagonal Causes", "#E6F4F1", PALETTE["teal"], fontsize=7.8)
    _draw_box(ax, 0.79, 0.41, 0.19, 0.24, "Alert Gates & Fixes\nFaith < 90% | Corr < 85%\nF&I > 5% -> Targeted Fix", "#FDECEA", PALETTE["coral"], fontsize=7.8)

    # Arrows cleanly routed between box boundaries
    ax.annotate("", xy=(0.242, 0.76), xytext=(0.208, 0.56), arrowprops=dict(arrowstyle="->", lw=1.4, color=PALETTE["navy"]))
    ax.annotate("", xy=(0.242, 0.29), xytext=(0.208, 0.50), arrowprops=dict(arrowstyle="->", lw=1.4, color=PALETTE["navy"]))
    ax.annotate("", xy=(0.522, 0.34), xytext=(0.478, 0.70), arrowprops=dict(arrowstyle="->", lw=1.4, color=PALETTE["teal"]))
    ax.annotate("", xy=(0.522, 0.29), xytext=(0.478, 0.29), arrowprops=dict(arrowstyle="->", lw=1.4, color=PALETTE["steel"]))
    ax.annotate("", xy=(0.635, 0.642), xytext=(0.635, 0.408), arrowprops=dict(arrowstyle="<->", lw=1.3, color=PALETTE["amber"]))
    ax.annotate("", xy=(0.782, 0.50), xytext=(0.748, 0.31), arrowprops=dict(arrowstyle="->", lw=1.4, color=PALETTE["coral"]))
    ax.annotate("", xy=(0.782, 0.56), xytext=(0.748, 0.74), arrowprops=dict(arrowstyle="->", lw=1.4, color=PALETTE["amber"]))

    out = OUTPUTS_FIGURES_DIR / "fig8_monthly_evaluation_workflow.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def generate_all_figures() -> list[Path]:
    _configure_style()
    OUTPUTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        fig1_baseline_heatmap(),
        fig2_causes_bar(),
        fig3_revised_heatmap(),
        fig4_before_after_rates(),
        fig5_system_architecture(),
        fig6_demo_baseline_vs_improved(),
        fig7_ablation_chart(),
        fig8_monthly_evaluation_workflow(),
    ]
    return outputs


if __name__ == "__main__":
    generated = generate_all_figures()
    for p in generated:
        print(f"Generated: {p}")
