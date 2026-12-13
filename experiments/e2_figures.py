"""E2 figures (redraw from results/e2_episodes.csv)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import RES  # noqa: E402
from src.config import CHANNELS  # noqa: E402
from src.plotting import COLORS, L, save_both  # noqa: E402
from src.red import DEV_REDS  # noqa: E402

BASES = ["B0", "B1", "B2"]


def make_figures():
    ev = pd.read_csv(RES / "e2_episodes.csv")

    def draw_bars(lang):
        lb = L[lang]
        fig, axs = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True)
        x = np.arange(len(DEV_REDS))
        wdt = 0.26
        for i, b in enumerate(BASES):
            d = ev[ev.base == b]
            # seed-level means, then mean and range over the 3 development seeds
            sm = d.groupby(["red", "seed"]).L_sum.mean().unstack()
            m = sm.mean(axis=1).reindex(DEV_REDS)
            lo = sm.min(axis=1).reindex(DEV_REDS)
            hi = sm.max(axis=1).reindex(DEV_REDS)
            axs[0].bar(x + (i - 1) * wdt, m, wdt, color=COLORS[i], label=lb["pol"][b],
                       yerr=[m - lo, hi - m], capsize=1.5, error_kw={"lw": 0.6})
            cm = d.groupby("red").cost.mean().reindex(DEV_REDS)
            if b == "B1" and (RES / "e2_b1_imputed.csv").exists():   # imputed protection cost (hatched)
                cm = pd.read_csv(RES / "e2_b1_imputed.csv").groupby("red").cost.mean().reindex(DEV_REDS)
                axs[1].bar(x + (i - 1) * wdt, cm, wdt, color="none", edgecolor=COLORS[i], hatch="////", lw=0.6,
                           label=lb["var"]["B1-imputed"])
                continue
            axs[1].bar(x + (i - 1) * wdt, cm, wdt, color=COLORS[i])
        axs[0].set_ylabel(lb["loss_sum_short"])
        axs[0].legend(fontsize=6, ncol=1, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False)
        axs[1].set_ylabel(lb["cost"])
        axs[1].legend(fontsize=5.5, loc="upper left", frameon=False)
        axs[1].set_xticks(x)
        axs[1].set_xticklabels([lb["red"][r] for r in DEV_REDS], rotation=20, fontsize=6.5)
        fig.tight_layout()
        fig.text(0.01, -0.01, lb["oracle_note"], fontsize=4.5, ha="left", va="top")
        return fig

    save_both(draw_bars, "e2_loss_by_red")

    def draw_heat(lang):
        lb = L[lang]
        fig, axs = plt.subplots(1, 3, figsize=(3.5, 1.7), sharey=True)
        vmax = max(ev[(ev.base == b) & (ev.red == "S3")][[f"L_{c}" for c in CHANNELS[:12]]].mean().max()
                   for b in BASES)                                    # shared colour scale
        for ax, b in zip(axs, BASES):
            d = ev[(ev.base == b) & (ev.red == "S3")]
            M = d[[f"L_{c}" for c in CHANNELS[:12]]].mean().values.reshape(3, 4)
            im = ax.imshow(M, vmin=0, vmax=vmax, cmap="viridis")
            ax.set_xticks(range(4))
            ax.set_xticklabels(["G", "T", "C", "W"])
            ax.set_yticks(range(3))
            ax.set_yticklabels(["F", "D", "Rc"])
            ax.set_title(b + ("*" if b == "B1" else ""))
            ax.grid(False)
            for i in range(3):
                for j in range(4):
                    ax.text(j, i, f"{M[i, j]:.2f}".replace(".", "," if lang == "uk" else "."), ha="center",
                            va="center", fontsize=5, color="w" if M[i, j] < 0.6 * vmax else "k")
        fig.tight_layout()
        fig.text(0.01, -0.01, lb["oracle_note"], fontsize=4.5, ha="left", va="top")
        return fig

    save_both(draw_heat, "e2_channels_S3")


if __name__ == "__main__":
    make_figures()
