"""Generate Figure 4 (v3): Seed-Disjoint 11-Mask Quarter-Band Localization (0/971 eval overlap)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from _style import BLUE, DARK_GRAY, MID_GRAY, SKY, TEAL, VERMILION, apply_style, save_fig

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "verified_runs"


def add_y_axis_break(ax: plt.Axes, y_ax: float = 0.055) -> None:
    """Draw diagonal // break marks near the bottom of the left y-spine."""
    gap = 0.015
    dx = 0.020
    dy = 0.016
    ax.plot(
        [0.0, 0.0],
        [y_ax - gap, y_ax + gap],
        transform=ax.transAxes,
        color="white",
        linewidth=2.5,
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


def plot_panel(
    ax: plt.Axes,
    mdata: dict,
    title: str,
    dom_idx: int,
    drop_idx: int,
    ylim: tuple[float, float],
    labels: list[str],
    annot_text: str,
    annot_xy: tuple[float, float],
    annot_xytext: tuple[float, float],
    legend_loc: str,
    dom_label_inside: bool = False,
) -> None:
    masks = mdata["masks"]
    base_v = masks["base_zero"]["auroc"]
    full_v = masks["full_lora"]["auroc"]

    keys = [
        "only_Q1",
        "only_Q2",
        "only_Q3",
        "only_Q4",
        "drop_Q1",
        "drop_Q2",
        "drop_Q3",
        "drop_Q4",
        "drop_top4_norm_layers",
    ]
    vals = [masks[k]["auroc"] for k in keys]
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.35, 5.35, 6.35, 7.35, 8.65])

    colors = []
    for i in range(9):
        if i == dom_idx:
            colors.append(BLUE)
        elif i == 4 + drop_idx:
            colors.append(VERMILION)
        elif i < 4:
            colors.append("#CBD5E1" if i == 3 else SKY)
        elif i < 8:
            colors.append("#CBD5E1")
        else:
            colors.append(DARK_GRAY)

    bars = ax.bar(x, vals, width=0.72, color=colors, edgecolor="#222222", linewidth=0.55, zorder=3)
    ax.axhline(base_v, color=MID_GRAY, linestyle="--", linewidth=1.0, zorder=2)
    ax.axhline(full_v, color=TEAL, linestyle="--", linewidth=1.1, zorder=2)

    ax.axvline(3.675, color="#D1D5DB", linestyle=":", linewidth=0.8, zorder=1)
    ax.axvline(8.0, color="#D1D5DB", linestyle=":", linewidth=0.8, zorder=1)

    yrange = ylim[1] - ylim[0]
    for i, (b, v) in enumerate(zip(bars, vals)):
        is_hi = i in (dom_idx, 4 + drop_idx)
        if i == dom_idx and dom_label_inside:
            ax.text(
                b.get_x() + b.get_width() / 2,
                v - 0.028 * yrange,
                f"{v:.4f}",
                ha="center",
                va="top",
                rotation=90,
                fontsize=5.8,
                fontweight="bold",
                color="white",
                zorder=5,
            )
        else:
            col = BLUE if i == dom_idx else (VERMILION if i == 4 + drop_idx else "#1A1A1A")
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.015 * yrange,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=5.8,
                fontweight="bold" if is_hi else "normal",
                color=col,
                bbox=dict(boxstyle="square,pad=0.09", fc="white", ec="none", alpha=0.98),
                zorder=6,
            )

    ax.annotate(
        annot_text,
        xy=annot_xy,
        xytext=annot_xytext,
        ha="center",
        va="center",
        fontsize=5.6,
        fontweight="bold",
        color="#1A1A1A",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec=BLUE, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.85, connectionstyle="arc3,rad=0.12"),
        zorder=6,
    )

    ax.legend(
        handles=[
            Line2D([0], [0], color=TEAL, linestyle="--", lw=1.1, label=f"full_lora ({full_v:.4f})"),
            Line2D([0], [0], color=MID_GRAY, linestyle="--", lw=1.0, label=f"base_zero ({base_v:.4f})"),
        ],
        loc=legend_loc,
        frameon=True,
        facecolor="white",
        edgecolor="#E5E7EB",
        fontsize=5.6,
        handlelength=1.3,
        borderpad=0.25,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=5.8)
    ax.set_xlim(-0.6, 9.25)
    ax.set_ylim(*ylim)
    ax.set_ylabel("TriviaQA Disjoint AUROC")
    ax.set_title(title, pad=7, fontsize=7.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6, zorder=0)
    add_y_axis_break(ax)


def main() -> None:
    apply_style()
    j = json.loads((DATA_DIR / "v3_sidequest_c_disjoint_results.json").read_text())
    assert j["n_overlap_with_eval"] == 0

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(8.2, 3.05), gridspec_kw={"wspace": 0.23})

    om = j["models"]["olmo2_7b"]
    om_c = om["paired_bootstrap_contrasts"]
    labels_a = [
        "only\nQ1\nL0–7",
        "only\nQ2\nL8–15",
        "only\nQ3\nL16–23",
        "only\nQ4\nL24–31",
        "drop\nQ1",
        "drop\nQ2",
        "drop\nQ3",
        "drop\nQ4",
        "drop\ntop4",
    ]
    plot_panel(
        ax=ax_a,
        mdata=om,
        title="(a) OLMo-2-7B (32L, n=500, seed=1337; 0/971 overlap)",
        dom_idx=1,
        drop_idx=1,
        ylim=(0.770, 0.867),
        labels=labels_a,
        annot_text=(
            f"only_Q2: {om['masks']['only_Q2']['lift_retained_pct']:.1f}% lift "
            f"(ECE {om['masks']['only_Q2']['ece']:.3f} vs {om['masks']['full_lora']['ece']:.3f})\n"
            f"drop_Q2: {om_c['drop_Q2_vs_full']['delta_auroc']['point']:+.4f} "
            f"(p={om_c['drop_Q2_vs_full']['delta_auroc']['p_two_sided']:.4f}); "
            f"drop_Q3: p={om_c['drop_Q3_vs_full']['delta_auroc']['p_two_sided']:.3f}"
        ),
        annot_xy=(1.0, om["masks"]["only_Q2"]["auroc"] + 0.002),
        annot_xytext=(2.68, 0.8565),
        legend_loc="upper right",
        dom_label_inside=True,
    )

    qm = j["models"]["qwen25_7b"]
    qm_c = qm["paired_bootstrap_contrasts"]
    labels_b = [
        "only\nQ1\nL0–6",
        "only\nQ2\nL7–13",
        "only\nQ3\nL14–20",
        "only\nQ4\nL21–27",
        "drop\nQ1",
        "drop\nQ2",
        "drop\nQ3",
        "drop\nQ4",
        "drop\ntop4",
    ]
    plot_panel(
        ax=ax_b,
        mdata=qm,
        title="(b) Qwen2.5-7B (28L, n=500, seed=1337; 0/971 overlap)",
        dom_idx=2,
        drop_idx=2,
        ylim=(0.844, 0.910),
        labels=labels_b,
        annot_text=(
            f"only_Q3: {qm['masks']['only_Q3']['lift_retained_pct']:.1f}% (full vs base p=0.068;\n"
            f"ECE {qm['masks']['only_Q3']['ece']:.3f} vs {qm['masks']['full_lora']['ece']:.3f}); "
            f"drop_Q3: p={qm_c['drop_Q3_vs_full']['delta_auroc']['p_two_sided']:.4f}"
        ),
        annot_xy=(2.0, qm["masks"]["only_Q3"]["auroc"] + 0.010),
        annot_xytext=(6.05, 0.9015),
        legend_loc="upper left",
        dom_label_inside=False,
    )

    fig.legend(
        handles=[
            Patch(fc=BLUE, ec="#222222", lw=0.55, label="Dominant mid-band quarter (only_Q2 / only_Q3)"),
            Patch(fc=VERMILION, ec="#222222", lw=0.55, label="Matching knockout (drop_Q2 / drop_Q3)"),
            Patch(fc=SKY, ec="#222222", lw=0.55, label="Other single quarters (Q1–Q3)"),
            Patch(fc="#CBD5E1", ec="#222222", lw=0.55, label="Q4 / non-target drop_Q"),
            Patch(fc=DARK_GRAY, ec="#222222", lw=0.55, label="drop_top4 norm layers"),
        ],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.07),
        frameon=True,
        facecolor="white",
        edgecolor="#E5E7EB",
        fontsize=6.0,
        columnspacing=1.0,
        handlelength=1.2,
    )
    plt.subplots_adjust(bottom=0.22)
    save_fig(fig, "fig4_mid_depth.pdf", "fig4.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
