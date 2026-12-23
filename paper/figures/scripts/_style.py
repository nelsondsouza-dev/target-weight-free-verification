"""Shared ICML/NeurIPS Okabe-Ito plotting style for Paper #1."""
from pathlib import Path
import matplotlib as mpl

ROOT = Path(__file__).resolve().parents[2]
LOG_PATH = ROOT / "inputs" / "experimental_log.json"
FIG_DIR = ROOT / "figures"
PREVIEW_DIR = FIG_DIR / "preview"

# Okabe-Ito colorblind-safe palette
BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
AMBER = "#E69F00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
DARK_GRAY = "#4D4D4D"
MID_GRAY = "#8C8C8C"
LIGHT_GRAY = "#E5E7EB"
INK = "#1A1A1A"


def apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.edgecolor": DARK_GRAY,
        "axes.labelcolor": INK,
        "xtick.color": DARK_GRAY,
        "ytick.color": DARK_GRAY,
        "text.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def save_fig(fig, pdf_name: str, png_name: str, dpi: int = 300) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / pdf_name
    png_path = PREVIEW_DIR / png_name
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.06, facecolor="white")
