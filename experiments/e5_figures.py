"""E5 figure: attribution fidelity per variant (redraw from results/e5_samples.csv)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import RES  # noqa: E402
from src.plotting import COLORS, L, save_both  # noqa: E402

VARIANTS = ["P-scalar", "P-dec", "P-cm-M1", "P-cm-learned", "P-cm-oracle", "P-tucker"]


def make_figures():
    df = pd.read_csv(RES / "e5_samples.csv")
    per_seed = df.groupby(["variant", "seed"])[["rho_12", "sign_12", "top_12"]].mean().reset_index()

    def draw(lang):
        lb = L[lang]
        fig, axs = plt.subplots(1, 3, figsize=(3.5, 2.3), sharey=False)
        for ax, col, lab in zip(axs, ("rho_12", "sign_12", "top_12"), (lb["rho"], lb["sign"], lb["top"])):
            for i, v in enumerate(VARIANTS):
                d = per_seed[per_seed.variant == v]
                ax.bar(i, d[col].mean(), 0.7, color=COLORS[i], alpha=0.85)
                ax.plot(np.full(len(d), i), d[col], "o", color="k", ms=1.8)
            ax.axhline({"rho_12": 0.0, "sign_12": 0.5, "top_12": 1 / 12}[col], color="0.3", lw=0.7, ls=":")
            ax.set_xticks(range(len(VARIANTS)))
            ax.set_xticklabels([lb["var"][v] for v in VARIANTS], rotation=90, fontsize=5.5)
            ax.set_title(lab, fontsize=6.5)
            ax.set_ylim(min(0, per_seed[col].min() - 0.05), 1.0)
            ax.tick_params(axis="y", labelsize=6)
        fig.tight_layout(w_pad=0.6)
        return fig
    save_both(draw, "e5_attribution")


if __name__ == "__main__":
    make_figures()
