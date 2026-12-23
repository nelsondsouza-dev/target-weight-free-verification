"""Generate Figure 1: Target-Weight-Free Cross-Family Verification Pipeline (v3)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from _style import (
    BLUE,
    DARK_GRAY,
    INK,
    MID_GRAY,
    SKY,
    TEAL,
    VERMILION,
    apply_style,
    save_fig,
)


def rounded_box(ax, x, y, w, h, fc, ec, lw=1.0, r=1.4, ls="-", zorder=2):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def main() -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 2.95))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 43)
    ax.axis("off")

    # Stage 1: Target LLM
    rounded_box(ax, 1.0, 4.5, 21.0, 33.5, "#F8FAFC", DARK_GRAY, lw=1.1, r=1.5, zorder=1)
    rounded_box(ax, 1.0, 32.2, 21.0, 5.8, DARK_GRAY, DARK_GRAY, lw=0.0, r=1.3, zorder=2)
    ax.add_patch(plt.Rectangle((1.0, 32.2), 21.0, 1.8, fc=DARK_GRAY, ec="none", zorder=2))
    ax.text(11.5, 35.1, "1. Target LLM", ha="center", va="center", color="white", fontsize=8.4, fontweight="bold", zorder=3)

    ax.text(11.5, 29.0, "OLMo-2-7B, Qwen2.5-7B,\nor Llama-3.1-8B-Instruct", ha="center", va="center", fontsize=6.2, fontweight="bold", color=INK)
    ax.text(11.5, 24.3, "Prompt $q$ →\n1 greedy + 7 sampled", ha="center", va="center", fontsize=5.35, color=DARK_GRAY, linespacing=1.15)

    cands = [
        ("$y_0$: \"...\" (greedy)", 20.4, "#FFFFFF"),
        ("$y_1$: \"...\"", 16.5, "#FFFFFF"),
        ("$y_2 \\ldots y_6$", 12.6, "#F1F5F9"),
        ("$y_7$: \"...\"", 8.7, "#FFFFFF"),
    ]
    for label, cy, fc in cands:
        rounded_box(ax, 3.2, cy - 1.4, 16.6, 2.8, fc, MID_GRAY, lw=0.75, r=0.75, zorder=3)
        ax.text(11.5, cy, label, ha="center", va="center", fontsize=6.9, color=INK, zorder=4)

    ax.text(11.5, 5.8, "Black-box generation", ha="center", va="center", fontsize=6.5, style="italic", color=DARK_GRAY)

    # Text-Only Boundary
    ax.plot([26.5, 26.5], [4.0, 35.5], color=VERMILION, linestyle=(0, (4, 3)), linewidth=1.5, zorder=2)
    rounded_box(ax, 22.3, 36.4, 8.4, 4.8, "#FFF7ED", VERMILION, lw=0.9, r=0.9, zorder=4)
    ax.text(26.5, 38.8, "Text-Only\nBoundary", ha="center", va="center", fontsize=6.6, fontweight="bold", color=VERMILION, zorder=5)

    ax.text(26.5, 1.8, "No weights, states,\nor target log-probs", ha="center", va="center", fontsize=6.3, color=VERMILION, fontweight="bold")

    arr1 = FancyArrowPatch((22.1, 18.0), (30.8, 18.0), arrowstyle="-|>,head_length=4.5,head_width=3.0", color=INK, lw=1.35, zorder=5)
    ax.add_patch(arr1)
    ax.text(26.5, 20.0, "$(q, y_k)$\ntext", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=INK,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.94), zorder=6)

    # Stage 2: External Untrained Prompt or Full-Depth / Mid-Band LoRA
    rounded_box(ax, 31.0, 4.5, 31.5, 33.5, "#F0F7FC", BLUE, lw=1.15, r=1.5, zorder=1)
    rounded_box(ax, 31.0, 32.2, 31.5, 5.8, BLUE, BLUE, lw=0.0, r=1.3, zorder=2)
    ax.add_patch(plt.Rectangle((31.0, 32.2), 31.5, 1.8, fc=BLUE, ec="none", zorder=2))
    ax.text(46.75, 35.1, "2. External Verifier $V_\\theta$", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold", zorder=3)

    # Top inset: Full-Depth PopQA LoRA & Masking (Sec. 5) -> straight horizontal arrow into Saerens EM
    rounded_box(ax, 32.6, 15.6, 28.3, 15.1, "white", SKY, lw=0.85, r=1.0, zorder=2)
    ax.text(46.75, 29.0, "Full-Depth LoRA & Band Tests (H3)", ha="center", va="center", fontsize=5.2, fontweight="bold", color=BLUE, zorder=3)

    bands = [
        ("Q1 (early)", "#E5E7EB", DARK_GRAY, False, 16.9),
        ("Q2 (OLMo)", "#DBEAFE", INK, True, 19.65),
        ("Q3 (Qwen)", "#DBEAFE", INK, True, 22.4),
        ("Q4 (late)", "#E5E7EB", DARK_GRAY, False, 25.15),
    ]
    for name, fc, tc, active, by in bands:
        ec = BLUE if active else MID_GRAY
        lw = 0.95 if active else 0.55
        rounded_box(ax, 33.6, by, 11.2, 2.15, fc, ec, lw=lw, r=0.45, zorder=3)
        ax.text(39.2, by + 1.08, name, ha="center", va="center", fontsize=5.9, fontweight="bold" if active else "normal", color=tc, zorder=4)

    ax.text(52.9, 24.4, "Masking:\nQ1–Q4 & drop_top4\n(Sec. 5.1–5.2)", ha="center", va="center", fontsize=5.35, fontweight="bold", color=BLUE, zorder=4)
    ax.text(52.9, 18.7, "Native controls:\nmatched-lr / param\n(Sec. 5.3)", ha="center", va="center", fontsize=4.95, color=DARK_GRAY, zorder=4)

    # Bottom pill: Untrained Base direct branch -> straight horizontal dashed arrow into Reranking (skips EM)
    rounded_box(ax, 32.6, 8.6, 28.3, 5.4, "#FFFBEB", "#B45309", lw=0.85, r=0.85, zorder=2)
    ax.text(46.75, 11.95, "Untrained Base (0-shot YES/NO)", ha="center", va="center", fontsize=5.95, fontweight="bold", color="#92400E", zorder=3)
    ax.text(46.75, 9.95, "Frozen backbone · Direct scoring control (H1)", ha="center", va="center", fontsize=4.95, color=INK, zorder=3)

    ax.text(46.75, 6.2, "Post-answer: $\\hat{p}_\\theta = \\sigma(\\ell_\\theta),\\; \\ell_\\theta = \\ell_{\\mathrm{YES}} - \\ell_{\\mathrm{NO}}$", ha="center", va="center", fontsize=5.55, fontweight="bold", color=INK)

    # Two parallel, non-crossing horizontal arrows from Stage 2 to Stage 3
    arr_lora = FancyArrowPatch((61.0, 25.15), (68.3, 25.15), arrowstyle="-|>,head_length=4.2,head_width=2.7", color=BLUE, lw=1.35, zorder=5)
    ax.add_patch(arr_lora)
    ax.text(64.65, 26.6, "LoRA", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=BLUE,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.96), zorder=6)

    arr_bypass = FancyArrowPatch((61.0, 11.3), (68.3, 11.3), arrowstyle="-|>,head_length=4.2,head_width=2.7",
                                 color="#B45309", lw=1.2, linestyle="--", zorder=5)
    ax.add_patch(arr_bypass)
    ax.text(64.65, 12.75, "0-shot", ha="center", va="bottom", fontsize=4.85, fontweight="bold", color="#92400E",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.96), zorder=6)

    # Stage 3: Saerens EM (LoRA path) & Selection
    rounded_box(ax, 66.8, 4.5, 32.2, 33.5, "#F0FDF4", TEAL, lw=1.15, r=1.5, zorder=1)
    rounded_box(ax, 66.8, 32.2, 32.2, 5.8, TEAL, TEAL, lw=0.0, r=1.3, zorder=2)
    ax.add_patch(plt.Rectangle((66.8, 32.2), 32.2, 1.8, fc=TEAL, ec="none", zorder=2))
    ax.text(82.9, 35.1, "3. Prior Shift & Selection", ha="center", va="center", color="white", fontsize=8.4, fontweight="bold", zorder=3)

    rounded_box(ax, 68.4, 19.6, 29.0, 11.1, "white", TEAL, lw=0.85, r=0.95, zorder=2)
    ax.text(82.9, 28.9, "Zero-Label Prior Shift (Sec. 4)", ha="center", va="center", fontsize=6.25, fontweight="bold", color=TEAL, zorder=3)
    ax.text(82.9, 25.3, "Saerens EM (unified $\\pi_{\\mathrm{src,dev}}$)\nvs. $T_{\\mathrm{LLR}}$ / BCTS scaling (H2)", ha="center", va="center", fontsize=5.15, color=INK, linespacing=1.22, zorder=3)
    ax.text(82.9, 21.3, "Diagnostic: $\\Delta \\ell_{z=0}$, $\\Delta \\ell_{z=1}$ shift", ha="center", va="center", fontsize=5.15, style="italic", color=DARK_GRAY, zorder=3)

    arr3 = FancyArrowPatch((82.9, 19.5), (82.9, 16.5), arrowstyle="-|>,head_length=4,head_width=2.6", color=TEAL, lw=1.2, zorder=4)
    ax.add_patch(arr3)
    ax.text(84.2, 18.0, "$p_{\\mathrm{cal}}$", ha="left", va="center", fontsize=6.8, fontweight="bold", color=TEAL)

    rounded_box(ax, 68.4, 5.7, 29.0, 10.7, "white", DARK_GRAY, lw=0.85, r=0.95, zorder=2)
    ax.text(82.9, 14.3, "Reranking & Selective Utility", ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK, zorder=3)
    ax.text(82.9, 11.0, "Best-of-8 vs. Greedy / WB NLL", ha="center", va="center", fontsize=5.35, color=INK, zorder=3)
    ax.text(82.9, 7.6, "Bayes $U_2$@2/3 vs. SC@8$^*$", ha="center", va="center", fontsize=5.55, color=DARK_GRAY, zorder=3)

    save_fig(fig, "fig1_architecture.pdf", "fig1.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
