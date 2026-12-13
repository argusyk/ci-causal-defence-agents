"""E6 figure: blue policies vs red classes, and paired differences (redraw from results/e6_eval_episodes.csv)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import RES  # noqa: E402
from src.plotting import COLORS, L, save_both  # noqa: E402
from src.red import DEV_REDS  # noqa: E402

BLUES = ["blue_E4", "blue_ctrl", "blue_co"]
CLASSES = ["dev", "learned_final", "exploiter_E4", "exploiter_ctrl", "exploiter_co"]
PI = {"blue_E4": "$\\pi_1$", "blue_ctrl": "$\\pi_2$", "blue_co": "$\\pi_3$"}
EXTRA = {"en": {"dev": "S1–S3,\nrandom,\nswitcher", "final": "learned red\n(final co-\ntraining round)",
                "expl": "exploiter\nof {}", "diff": "paired difference\nof return"},
         "uk": {"dev": "S1–S3,\nвипадкова,\nперемикач", "final": "навчений\nчервоний\n(останній раунд)",
                "expl": "експлуататор\nпроти {}", "diff": "парна різниця\nвіддачі"}}


def make_figures():
    df = pd.read_csv(RES / "e6_eval_episodes.csv")
    df["red_class"] = np.where(df.red.isin(DEV_REDS), "dev", df.red)
    ps = df.groupby(["variant", "red_class", "seed"]).return_scalar.mean().reset_index()
    piv = ps.pivot_table(index=["red_class", "seed"], columns="variant", values="return_scalar")

    def draw(lang):
        lb, ex = L[lang], EXTRA[lang]
        names = {"dev": ex["dev"], "learned_final": ex["final"],
                 "exploiter_E4": ex["expl"].format(PI["blue_E4"]), "exploiter_ctrl": ex["expl"].format(PI["blue_ctrl"]),
                 "exploiter_co": ex["expl"].format(PI["blue_co"])}
        fig, axs = plt.subplots(2, 1, figsize=(3.5, 4.4), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
        x = np.arange(len(CLASSES))
        w = 0.24
        ax = axs[0]
        for i, b in enumerate(BLUES):
            d = ps[ps.variant == b]
            m = d.groupby("red_class").return_scalar.mean().reindex(CLASSES)
            lo = d.groupby("red_class").return_scalar.min().reindex(CLASSES)
            hi = d.groupby("red_class").return_scalar.max().reindex(CLASSES)
            ax.errorbar(x + (i - 1) * w, m, yerr=[m - lo, hi - m], fmt="o", ms=3.2, color=COLORS[i], mec="k",
                        mew=0.3, elinewidth=0.6, capsize=1.2, label=PI[b] + ": " + lb["blue_tr"][b.split("_")[1]])
        ax.set_ylabel(lb["eval_ret"])
        ax.legend(fontsize=5.5, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
        ax = axs[1]
        for i, (a, b) in enumerate((("blue_co", "blue_E4"), ("blue_co", "blue_ctrl"))):
            dd = (piv[a] - piv[b]).unstack(0).reindex(columns=CLASSES)
            off = (i - 0.5) * w
            for j, c in enumerate(CLASSES):
                ax.plot(np.full(len(dd), j + off), dd[c], "o", ms=2.2, color=COLORS[3 + i], alpha=0.7)
            ax.plot(x + off, dd.mean().values, "_", ms=9, mew=1.6, color=COLORS[3 + i], label=f"{PI[a]} − {PI[b]}")
        ax.axhline(0, color="0.4", lw=0.6)
        ax.set_ylabel(ex["diff"])
        ax.legend(fontsize=5.5, loc="upper right", frameon=False, ncol=2)
        ax.set_xticks(x)
        ax.set_xticklabels([names[c] for c in CLASSES], fontsize=5.0)
        fig.tight_layout()
        return fig
    save_both(draw, "e6_adversary")


if __name__ == "__main__":
    make_figures()
