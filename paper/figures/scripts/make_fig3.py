"""Generate Figure 3: Zero-Label Saerens EM & T_LLR/BCTS Overshoot Falsification (v3)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from _style import (
    AMBER,
    BLUE,
    DARK_GRAY,
    INK,
    MID_GRAY,
    TEAL,
    VERMILION,
    apply_style,
    save_fig,
)

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "verified_runs"


def main() -> None:
    apply_style()
    ts = json.loads((DATA_DIR / "v3_t_source_em_results.json").read_text())
    assert ts["unified_source_prior"] == "pi_src_dev"
    assert ts["em_fit_pool"] == "all_cands_flattened_single_fit"

    # Programmatic verification across all 14 non-combined cells
    cells_14 = [
        (t, d, v, vd)
        for t, td in ts["targets"].items()
        for d, dd in td["domains"].items()
        if d != "all_combined"
        for v, vd in dd.items()
    ]
    assert len(cells_14) == 14
    bcts_worse_14 = sum(
        1 for _, _, _, vd in cells_14
        if vd["methods"]["bcts_em"]["ece"] > vd["methods"]["saerens_em"]["ece"]
    )
    tllr_worse_14 = sum(
        1 for _, _, _, vd in cells_14
        if vd["methods"]["t_source_llr_em"]["ece"] > vd["methods"]["saerens_em"]["ece"]
    )
    dz0_vals = [vd["conditional_shift_all_cands"]["delta_z_y0"] for _, _, _, vd in cells_14]
    assert all(z > 0 for z in dz0_vals)

    # Panel A: Greedy ECE across Raw, Saerens EM, T_LLR + EM, and BCTS + EM (all v3 pi_src_dev)
    specs_a = [
        ("Llama\nTQA\n(OLMo)", "blackbox_llama31_8b", "triviaqa_val", "olmo2_7b"),
        ("Llama\nElem\n(OLMo)", "blackbox_llama31_8b", "chemical_elements", "olmo2_7b"),
        ("Qwen\nElem\n(OLMo)", "cold_qwen25_7b", "chemical_elements", "olmo2_7b"),
        ("Llama\nCap\n(OLMo)", "blackbox_llama31_8b", "national_capitals", "olmo2_7b"),
        ("Llama\nElem\n(Qwen)", "blackbox_llama31_8b", "chemical_elements", "qwen25_7b"),
        ("OLMo\nSelf*\n(Elem)", "cold_olmo2_7b", "chemical_elements", "olmo2_7b"),
    ]

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(7.4, 3.35),
        gridspec_kw={"width_ratios": [1.30, 1.0], "wspace": 0.27},
    )

    labels_a = [s[0] for s in specs_a]
    raw_ece = [ts["targets"][t]["domains"][d][v]["methods"]["raw"]["ece"] for _, t, d, v in specs_a]
    em_ece = [ts["targets"][t]["domains"][d][v]["methods"]["saerens_em"]["ece"] for _, t, d, v in specs_a]
    tllr_ece = [ts["targets"][t]["domains"][d][v]["methods"]["t_source_llr_em"]["ece"] for _, t, d, v in specs_a]
    bcts_ece = [ts["targets"][t]["domains"][d][v]["methods"]["bcts_em"]["ece"] for _, t, d, v in specs_a]

    ext_ratios = [r / e for r, e in zip(raw_ece[:5], em_ece[:5])]
    olmo_ext_ratios = [r / e for r, e in zip(raw_ece[:4], em_ece[:4])]
    bcts_worse_6 = sum(1 for e, b in zip(em_ece, bcts_ece) if b > e)
    tllr_worse_6 = sum(1 for e, tl in zip(em_ece, tllr_ece) if tl > e)
    print(
        f"Verified 14 cells: BCTS worse {bcts_worse_14}/14, T_LLR worse {tllr_worse_14}/14, "
        f"delta_z_y0 in [{min(dz0_vals):.2f}, {max(dz0_vals):.2f}]"
    )
    print(
        f"Verified 6 plotted pairs: ext ECE ratio [{min(ext_ratios):.2f}x, {max(ext_ratios):.2f}x] "
        f"(OLMo-scored [{min(olmo_ext_ratios):.2f}x, {max(olmo_ext_ratios):.2f}x]), "
        f"BCTS worse {bcts_worse_6}/6, T_LLR worse {tllr_worse_6}/6"
    )

    x = np.arange(len(labels_a))
    w = 0.20
    ax_a.bar(x - 1.5 * w, raw_ece, width=w, color=MID_GRAY, edgecolor="#222222", linewidth=0.5, label="Raw", zorder=3)
    ax_a.bar(x - 0.5 * w, em_ece, width=w, color=TEAL, edgecolor="#222222", linewidth=0.5, label="Saerens EM", zorder=3)
    ax_a.bar(x + 0.5 * w, tllr_ece, width=w, color=AMBER, edgecolor="#222222", linewidth=0.5, label="$T_{\\mathrm{LLR}}$ + EM", zorder=3)
    ax_a.bar(x + 1.5 * w, bcts_ece, width=w, color=VERMILION, edgecolor="#222222", linewidth=0.5, label="BCTS + EM", zorder=3)

    ax_a.axvline(4.5, color=VERMILION, linestyle=":", linewidth=1.0, zorder=2)

    ax_a.annotate(
        f"BCTS worsens overshoot\n({em_ece[-1]:.2f} → {bcts_ece[-1]:.2f})",
        xy=(5 + 1.5 * w, bcts_ece[-1] + 0.012),
        xytext=(3.60, 0.85),
        ha="center",
        va="center",
        fontsize=6.0,
        fontweight="bold",
        color=VERMILION,
        bbox=dict(boxstyle="round,pad=0.23", fc="#FFF7ED", ec=VERMILION, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.9, connectionstyle="arc3,rad=-0.12"),
        zorder=5,
    )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels_a, fontsize=6.5)
    ax_a.set_ylim(0, 0.98)
    ax_a.set_ylabel("Greedy ECE (lower is better)", fontsize=8.8)
    ax_a.set_title("(a) OOD Greedy ECE: EM vs. Source Scaling", pad=7)
    ax_a.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6, zorder=0)
    ax_a.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#E5E7EB",
        fontsize=6.1,
        columnspacing=0.8,
        handlelength=1.1,
        borderpad=0.32,
    )

    # Panel B: True target accuracy vs estimated prior (arrows from Saerens EM -> T_LLR + EM)
    grid_vals = np.linspace(0.16, 1.05, 100)
    ax_b.fill_between(grid_vals, grid_vals - 0.03, grid_vals + 0.03, color=TEAL, alpha=0.12, zorder=1)
    ax_b.plot([0.16, 1.05], [0.16, 1.05], color=DARK_GRAY, linestyle="--", linewidth=1.0, zorder=2)

    pts = [
        ("OLMo Self\nElem*", "cold_olmo2_7b", "chemical_elements", "olmo2_7b", (0.31, 0.54), VERMILION),
        ("Llama TQA\n(OLMo)", "blackbox_llama31_8b", "triviaqa_val", "olmo2_7b", (0.74, 0.53), TEAL),
        ("Llama TQA\n(Qwen)*", "blackbox_llama31_8b", "triviaqa_val", "qwen25_7b", (0.81, 0.96), VERMILION),
        ("Qwen Elem\n(OLMo)", "cold_qwen25_7b", "chemical_elements", "olmo2_7b", (0.56, 0.43), TEAL),
        ("Llama Elem\n(Qwen)", "blackbox_llama31_8b", "chemical_elements", "qwen25_7b", (0.89, 0.59), BLUE),
        ("Llama Elem\n(OLMo)", "blackbox_llama31_8b", "chemical_elements", "olmo2_7b", (0.89, 0.72), TEAL),
    ]

    for lbl, t, d, v, (tx, ty), col in pts:
        vd = ts["targets"][t]["domains"][d][v]
        px = vd["pi_true_greedy"]
        y_em = vd["methods"]["saerens_em"]["pi_em"]
        y_tl = vd["methods"]["t_source_llr_em"]["pi_em"]
        ax_b.scatter([px], [y_em], s=44, marker="o", color=col, edgecolor="#111111", linewidth=0.6, zorder=4)
        # Keep every T_LLR+EM triangle strictly at exact pi_true (no misleading x-jitter)
        ax_b.scatter([px], [y_tl], s=32, marker="^", color=AMBER, edgecolor="#111111", linewidth=0.55, zorder=5)
        if abs(y_tl - y_em) >= 0.015:
            ax_b.annotate("", xy=(px, y_tl), xytext=(px, y_em),
                          arrowprops=dict(arrowstyle="-|>,head_length=0.30,head_width=0.18", color="#111111", lw=0.8,
                                          shrinkA=3.6, shrinkB=3.2), zorder=6)
        ax_b.annotate(
            lbl,
            xy=(px, y_em),
            xytext=(tx, ty),
            ha="center",
            va="center",
            fontsize=6.1,
            fontweight="bold" if "*" in lbl else "normal",
            color=col if "*" in lbl or col == BLUE else INK,
            arrowprops=dict(arrowstyle="-", color=MID_GRAY, lw=0.55, shrinkA=1, shrinkB=4),
            zorder=6,
        )

    ax_b.text(
        0.35,
        0.415,
        "±0.03 band",
        rotation=35,
        fontsize=5.9,
        color=TEAL,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82),
        zorder=4,
    )

    leg_b = [
        Line2D([0], [0], marker="o", color="none", mfc=TEAL, mec="#111111", ms=5.0, label="Saerens EM (dev $T{=}1$)"),
        Line2D([0], [0], marker="o", color="none", mfc=BLUE, mec="#111111", ms=5.0, label="Under-predicted pair"),
        Line2D([0], [0], marker="o", color="none", mfc=VERMILION, mec="#111111", ms=5.0, label="Overshoot pair*"),
        Line2D([0], [0], marker="^", color="none", mfc=AMBER, mec="#111111", ms=5.0, label="$T_{\\mathrm{LLR}}$ + EM (shift)"),
        Patch(fc=TEAL, alpha=0.15, ec="none", label="±0.03 band"),
    ]
    ax_b.legend(
        handles=leg_b,
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#E5E7EB",
        fontsize=5.9,
        borderpad=0.30,
        labelspacing=0.22,
        bbox_to_anchor=(0.0, 1.0),
    )

    ax_b.set_xlim(0.18, 1.04)
    ax_b.set_ylim(0.34, 1.05)
    ax_b.set_xlabel("True Target Accuracy ($\\pi_{\\mathrm{true}}$)", fontsize=8.8)
    ax_b.set_ylabel("Zero-Label Estimated Prior ($\\hat{\\pi}_{\\mathrm{EM}}$)", fontsize=8.8)
    ax_b.set_title("(b) Prior Recovery & $T_{\\mathrm{LLR}}$ Shift", pad=7)
    ax_b.grid(True, linestyle="--", alpha=0.35, linewidth=0.6, zorder=0)

    save_fig(fig, "fig3_prior_shift_em.pdf", "fig3.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
