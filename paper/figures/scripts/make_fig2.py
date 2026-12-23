"""Generate Figure 2 (v1.2): Sealed Cold OOD & Blind Third-Family Parity incl. Untrained Base Controls."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from _style import (
    AMBER,
    BLUE,
    DARK_GRAY,
    LOG_PATH,
    MID_GRAY,
    PURPLE,
    SKY,
    TEAL,
    VERMILION,
    apply_style,
    save_fig,
)

# Okabe-Ito Yellow for second untrained base control (distinct from AMBER, same warm family)
GOLD = "#F0E442"


def wilson_ci_err_pct(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return (lower_err_pp, upper_err_pp) 95% Wilson score interval half-widths in percentage points."""
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    lo = max(0.0, (center - half) * 100.0)
    hi = min(100.0, (center + half) * 100.0)
    val = p * 100.0
    return (val - lo, hi - val)


def add_y_axis_break(ax: plt.Axes, y_ax: float = 0.045) -> None:
    """Draw a subtle diagonal // break mark near the bottom of the left y-spine."""
    gap = 0.014
    dx = 0.024
    dy = 0.016
    ax.plot(
        [0.0, 0.0],
        [y_ax - gap, y_ax + gap],
        transform=ax.transAxes,
        color="white",
        linewidth=2.4,
        clip_on=False,
        zorder=6,
    )
    for y_off in (-gap, gap):
        ax.plot(
            [-dx, dx],
            [y_ax + y_off - dy, y_ax + y_off + dy],
            transform=ax.transAxes,
            color=DARK_GRAY,
            linewidth=0.9,
            clip_on=False,
            zorder=7,
        )


def main() -> None:
    apply_style()
    with LOG_PATH.open("r", encoding="utf-8") as f:
        log = json.load(f)

    ce_q = log["track3_cold_ood"]["chemical_elements"]["qwen25_7b"]
    ce_n = ce_q["n"]
    ce_det = ce_q["greedy_detection"]["metrics"]
    ce_bo8_sel = ce_q["best_of_8"]["selectors"]

    bb = log["track3_blackbox_llama31"]["all_combined"]
    bb_n = bb["n"]
    bb_sel = bb["best_of_8"]["selectors"]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(8.6, 3.75),
        gridspec_kw={"width_ratios": [1.00, 1.32, 2.20], "wspace": 0.31},
    )

    # Consistent Okabe-Ito color semantics across all panels:
    #   Untrained Base (warm): Qwen Base = AMBER, OLMo Base = GOLD
    #   Trained LoRA (cool):   Qwen LoRA = SKY,   OLMo LoRA = BLUE, Ens LoRA = TEAL
    #   White-Box NLL:         PURPLE
    #   Baselines:             Greedy = MID_GRAY, SC@8 = DARK_GRAY
    #   Oracle ceiling line:   VERMILION (dashed)

    # ------------------------------------------------------------------
    # Panel A: Sealed Elements AUROC (Qwen2.5-7B, n=118) — no per-bar CIs in JSON
    # ------------------------------------------------------------------
    ax = axes[0]
    labels_a = ["Self\nBase", "Self\nLoRA", "Cross\nBase", "Cross\nLoRA", "WB\nmean"]
    vals_a = [
        ce_det["own_base_native_post"]["auroc"],
        ce_det["own_post_brier_lora"]["auroc"],
        ce_det["cross_base_native_post"]["auroc"],
        ce_det["cross_post_brier_lora"]["auroc"],
        ce_det["base_mean_nll"]["auroc"],
    ]
    colors_a = [AMBER, SKY, GOLD, BLUE, PURPLE]
    x_a = np.arange(len(labels_a))
    bars_a = ax.bar(x_a, vals_a, width=0.60, color=colors_a, edgecolor="#222222", linewidth=0.55, zorder=3)

    for i, (bar, v) in enumerate(zip(bars_a, vals_a)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.009,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.1,
            fontweight="bold" if i in (1, 3) else "normal",
        )

    ax.set_xticks(x_a)
    ax.set_xticklabels(labels_a, fontsize=6.2)
    ax.set_ylim(0.468, 0.88)
    ax.set_yticks([0.50, 0.60, 0.70, 0.80])
    ax.set_yticklabels(["0.50*", "0.60", "0.70", "0.80"], fontsize=6.8)
    ax.set_ylabel("AUROC (*0.50 = chance)", fontsize=8.0)
    add_y_axis_break(ax, y_ax=0.04)
    ax.set_title(f"(a) Elements AUROC\n(Qwen target, n={ce_n})", pad=7, fontsize=8.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6, zorder=0)

    # ------------------------------------------------------------------
    # Panel B: Sealed Elements Bo8 Accuracy (Qwen2.5-7B, n=118) w/ 95% Wilson CIs
    # ------------------------------------------------------------------
    ax = axes[1]
    keys_b = [
        ("Self LoRA", "self_post_brier_lora", SKY),
        ("Greedy", "greedy_always_answer", MID_GRAY),
        ("SC@8", "majority_vote", DARK_GRAY),
        ("Cross Base", "cross_base_native_post", GOLD),
        ("Self Base", "self_base_native_post", AMBER),
        ("Cross LoRA", "cross_post_brier_lora", BLUE),
    ]
    labels_b = [k[0] for k in keys_b]
    vals_b = [bb_v := ce_bo8_sel[k[1]]["acc"] * 100.0 for k in keys_b]
    errs_b = np.array([wilson_ci_err_pct(ce_bo8_sel[k[1]]["correct"], ce_n) for k in keys_b]).T
    colors_b = [k[2] for k in keys_b]
    oracle_b = ce_bo8_sel["oracle_pass_at_8"]["acc"] * 100.0

    x_b = np.arange(len(labels_b))
    bars_b = ax.bar(x_b, vals_b, width=0.58, color=colors_b, edgecolor="#222222", linewidth=0.55, zorder=3)
    ax.errorbar(
        x_b,
        vals_b,
        yerr=errs_b,
        fmt="none",
        ecolor="#222222",
        elinewidth=0.9,
        capsize=2.5,
        capthick=0.8,
        zorder=4,
    )
    ax.axhline(oracle_b, color=VERMILION, linestyle="--", linewidth=1.1, zorder=2)
    ax.text(-0.44, oracle_b + 0.45, f"Oracle: {oracle_b:.2f}%", ha="left", va="bottom", fontsize=6.2, fontweight="bold", color=VERMILION,
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.88), zorder=4)

    for i, (bar, v, err_hi) in enumerate(zip(bars_b, vals_b, errs_b[1])):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + err_hi + 0.55,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.0,
            fontweight="bold" if i in (0, 4, 5) else "normal",
        )

    ax.annotate(
        "Cross LoRA vs. Greedy: +6.8 pp (p=0.057)\nvs. Self Base: +0.9 pp (p=1.00)",
        xy=(4.88, vals_b[5] + errs_b[1][5] + 2.85),
        xytext=(2.30, 82.0),
        ha="center",
        va="center",
        fontsize=6.1,
        fontweight="bold",
        color=BLUE,
        bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec=BLUE, lw=0.65),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.85, connectionstyle="arc3,rad=-0.10"),
        zorder=5,
    )

    ax.set_xticks(x_b)
    ax.set_xticklabels(labels_b, fontsize=6.2, rotation=26, ha="right", rotation_mode="anchor")
    ax.set_ylim(43.0, 86.0)
    ax.set_yticks([50, 55, 60, 65, 70, 75, 80, 85])
    ax.tick_params(axis="y", labelsize=6.8)
    ax.set_ylabel("Best-of-8 Accuracy (%)", fontsize=8.0)
    add_y_axis_break(ax)
    ax.set_title(f"(b) Elements Bo8 Acc\n(Qwen target, n={ce_n})", pad=7, fontsize=8.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6, zorder=0)

    # ------------------------------------------------------------------
    # Panel C: Blind Llama-3.1-8B-Instruct Bo8 (all_combined, n=1,313) w/ 95% Wilson CIs
    # ------------------------------------------------------------------
    ax = axes[2]
    keys_c = [
        ("Greedy", "greedy_always_answer", MID_GRAY),
        ("SC@8", "majority_vote_sc8", DARK_GRAY),
        ("Qwen LoRA", "qwen_post_brier_lora", SKY),
        ("OLMo LoRA", "olmo_post_brier_lora", BLUE),
        ("WB sum", "target_min_sum_nll_whitebox_ref", PURPLE),
        ("Ens LoRA", "ext_ensemble_lora", TEAL),
        ("OLMo Base", "olmo_base_yesno", GOLD),
        ("Qwen Base", "qwen_base_yesno", AMBER),
    ]
    labels_c = [k[0] for k in keys_c]
    vals_c = [bb_sel[k[1]]["acc"] * 100.0 for k in keys_c]
    errs_c = np.array([wilson_ci_err_pct(bb_sel[k[1]]["correct"], bb_n) for k in keys_c]).T
    colors_c = [k[2] for k in keys_c]
    oracle_c = bb_sel["oracle_pass_at_8"]["acc"] * 100.0

    x_c = np.arange(len(labels_c))
    bars_c = ax.bar(x_c, vals_c, width=0.62, color=colors_c, edgecolor="#222222", linewidth=0.55, zorder=3)
    ax.errorbar(
        x_c,
        vals_c,
        yerr=errs_c,
        fmt="none",
        ecolor="#222222",
        elinewidth=0.9,
        capsize=2.2,
        capthick=0.8,
        zorder=4,
    )
    ax.axhline(oracle_c, color=VERMILION, linestyle="--", linewidth=1.1, zorder=2)
    ax.text(-0.42, oracle_c + 0.22, f"Oracle pass@8: {oracle_c:.2f}%", ha="left", va="bottom", fontsize=6.2, fontweight="bold", color=VERMILION,
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85), zorder=4)

    for i, (bar, v, err_hi) in enumerate(zip(bars_c, vals_c, errs_c[1])):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + err_hi + 0.24,
            f"{v:.2f}%",
            ha="center",
            va="bottom",
            fontsize=6.0,
            fontweight="bold" if i >= 4 else "normal",
        )

    ax.annotate(
        "Untrained base prompts\nedge LoRA & WB sum",
        xy=(6.5, vals_c[6] + errs_c[1][6] + 1.05),
        xytext=(5.0, 82.35),
        ha="center",
        va="center",
        fontsize=6.1,
        fontweight="bold",
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec=AMBER, lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=0.85, connectionstyle="arc3,rad=-0.12"),
        zorder=5,
    )

    ax.set_xticks(x_c)
    ax.set_xticklabels(labels_c, fontsize=6.2, rotation=26, ha="right", rotation_mode="anchor")
    ax.set_ylim(68.0, 84.5)
    ax.set_yticks([70, 72, 74, 76, 78, 80, 82, 84])
    ax.tick_params(axis="y", labelsize=6.8)
    ax.set_ylabel("Best-of-8 Accuracy (%)", fontsize=8.0)
    add_y_axis_break(ax)
    ax.set_title(f"(c) Blind Llama-3.1-8B Bo8\n(Pooled splits, n={bb_n:,})", pad=7, fontsize=8.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6, zorder=0)

    fig.legend(
        handles=[
            Patch(fc=AMBER, ec="#222222", lw=0.55, label="Qwen Base (untr.)"),
            Patch(fc=GOLD, ec="#222222", lw=0.55, label="OLMo Base (untr.)"),
            Patch(fc=SKY, ec="#222222", lw=0.55, label="Qwen LoRA"),
            Patch(fc=BLUE, ec="#222222", lw=0.55, label="OLMo LoRA"),
            Patch(fc=TEAL, ec="#222222", lw=0.55, label="Ens LoRA"),
            Patch(fc=PURPLE, ec="#222222", lw=0.55, label="White-Box NLL"),
            Patch(fc=MID_GRAY, ec="#222222", lw=0.55, label="Greedy"),
            Patch(fc=DARK_GRAY, ec="#222222", lw=0.55, label="SC@8"),
        ],
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.04),
        frameon=True,
        facecolor="white",
        edgecolor="#E5E7EB",
        fontsize=6.4,
        columnspacing=1.0,
        handlelength=1.1,
    )
    plt.subplots_adjust(bottom=0.26)

    save_fig(fig, "fig2_cross_family.pdf", "fig2.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
