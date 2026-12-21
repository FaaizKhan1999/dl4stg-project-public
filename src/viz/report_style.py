"""Shared style for the single-column report figures (results/figures/report/*_1col.*).

Matches IEEEtran: Times text and math, 8 pt labels/ticks/legends (annotations >= 7 pt), white
background, no grid. Preferred route is usetex with mathptmx, which embeds the same Type 1 Times
(NimbusRomNo9L) that pdflatex uses for the report. If LaTeX is not available, falls back to a
Times-compatible system font (TeX Gyre Termes, Nimbus Roman, Times New Roman) with STIX math and
Type 42 embedding. Either way the PDF has no Type 3 fonts. The full-size figures are not affected.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from functools import lru_cache

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

WHITE = "#ffffff"
LIGHT_GRID = "#e6e6e6"
FONT_SIZE = 8
SERIF_CANDIDATES = ("TeX Gyre Termes", "Nimbus Roman", "Times New Roman")
LATEX_PREAMBLE = r"\usepackage[T1]{fontenc}\usepackage{mathptmx}"


@lru_cache(maxsize=1)
def _usetex_works() -> bool:
    """True if latex + mathptmx + dvipng are installed and a test string renders."""
    if not (shutil.which("latex") and shutil.which("dvipng")):
        return False
    try:
        with plt.rc_context({"text.usetex": True, "text.latex.preamble": LATEX_PREAMBLE}):
            fig = plt.figure(figsize=(1, 1))
            fig.text(0.5, 0.5, r"Test 06:00--19:00 $y_{i,t}$")
            with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
                fig.savefig(f.name)
            plt.close(fig)
        return True
    except (RuntimeError, subprocess.CalledProcessError, FileNotFoundError):
        plt.close("all")
        return False


@lru_cache(maxsize=1)
def serif_font() -> str | None:
    """First Times-compatible font that matplotlib can find, or None."""
    for name in SERIF_CANDIDATES:
        try:
            fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
            return name
        except ValueError:
            continue
    return None


def font_used() -> str:
    if _usetex_works():
        return "usetex + mathptmx (Times: NimbusRomNo9L, Type 1)"
    f = serif_font()
    return f"{f} + STIX math (Type 42)" if f else "default serif (no Times-compatible font found)"


def rc() -> dict:
    p = {
        "font.size": FONT_SIZE, "axes.titlesize": FONT_SIZE, "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE, "ytick.labelsize": FONT_SIZE, "legend.fontsize": FONT_SIZE,
        "legend.title_fontsize": FONT_SIZE, "axes.titleweight": "bold", "lines.linewidth": 1.3,
        # white background, no theme, no grid (a figure that needs one turns it on: light, thin)
        "figure.facecolor": WHITE, "axes.facecolor": WHITE, "savefig.facecolor": WHITE,
        "savefig.edgecolor": WHITE, "savefig.transparent": False, "axes.grid": False,
        "grid.color": LIGHT_GRID, "grid.linewidth": 0.4,
        # keep the figure exactly as wide as set (3.5 in): no tight cropping
        "savefig.bbox": None,
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
    }
    if _usetex_works():
        p.update({"text.usetex": True, "text.latex.preamble": LATEX_PREAMBLE})
    else:
        f = serif_font()
        p.update({"text.usetex": False, "mathtext.fontset": "stix",
                  "font.serif": [f] if f else plt.rcParams["font.serif"]})
    return p


@contextmanager
def report_style():
    """Context for drawing and saving a single-column report figure."""
    with plt.rc_context(rc()):
        yield
