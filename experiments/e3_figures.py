"""E3 figures (redraw from results/e3_discovery.csv and e3_causal_discovery.json)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import RES  # noqa: E402
from src.config import GROUPS  # noqa: E402
from src.plotting import COLORS, L, save_both  # noqa: E402

CHL = ["F$_G$", "F$_T$", "F$_C$", "F$_W$", "D$_G$", "D$_T$", "D$_C$", "D$_W$",
       "Rc$_G$", "Rc$_T$", "Rc$_C$", "Rc$_W$"]


def make_figures():
    df = pd.read_csv(RES / "e3_discovery.csv")
    J = json.loads((RES / "e3_causal_discovery.json").read_text(encoding="utf-8"))
    main = df[df.W == 10]

    ph = pd.read_csv(RES / "e3_posthoc_relevance.csv")
    ph = ph[ph.tau == J["posthoc_relevance"]["tau_main"]]

    def draw_curve(lang):
        lb = L[lang]
        fig, axs = plt.subplots(2, 1, figsize=(3.5, 3.7), sharex=True)
        curves = ((main, "shd_vs_M1", lb["vs_M1"], "-"), (main, "shd_vs_oracle", lb["vs_or"], "-"),
                  (ph, "shd_Mhat_rel_vs_Mrel", lb["vs_rel"], "--"))
        for c, (d, col, lab, ls) in zip(COLORS, curves):
            g = d.groupby("n")[col]
            axs[0].errorbar(g.mean().index, g.mean().values, yerr=g.std().fillna(0).values, color=c, marker="o",
                            ms=2.5, capsize=1.5, lw=0.9, ls=ls, label=lab)
        axs[0].set_xscale("log")
        axs[0].set_ylabel(lb["shd_s"])
        axs[0].set_ylim(0, 29)
        axs[0].legend(fontsize=5.2, loc="upper right")
        for c, (col, lab, ls) in zip((COLORS[0], COLORS[2]), (("edges_Mhat", lb["Mhat"], "-"),
                                                             ("edges_Mhat_rel", lb["Mhat_rel"], "--"))):
            g = ph.groupby("n")[col]
            axs[1].errorbar(g.mean().index, g.mean().values, yerr=g.std().fillna(0).values, color=c, marker="o",
                            ms=2.5, capsize=1.5, lw=0.9, ls=ls, label=lab)
        axs[1].axhline(np.array(J["M1_structural_first_order"])[:, :12].sum(), color="0.3", lw=0.7, ls=":",
                       label=lb["M1n"])
        axs[1].axhline(ph.edges_Mrel.mean(), color=COLORS[2], lw=0.7, ls=":", label=lb["Mrel"])
        axs[1].set_xscale("log")
        axs[1].set_ylim(0, 48)
        axs[1].set_xlabel(lb["n_ep"])
        axs[1].set_ylabel(lb["edges"])
        axs[1].legend(fontsize=5.2, loc="upper left")
        for ax in axs:
            ax.set_xticks([50, 100, 200, 400, 800])
            ax.set_xticklabels(["50", "100", "200", "400", "800"], fontsize=6)
            ax.xaxis.set_minor_locator(plt.NullLocator())
        fig.tight_layout()
        return fig

    save_both(draw_curve, "e3_shd_vs_n")

    seed0 = str(J["seeds"][0])
    M1 = np.array(J["M1_structural_first_order"])[:, :12]
    Mor = np.array(J["M_oracle_by_seed"][seed0])[:, :12]
    Ml = np.array([int(ch) for ch in J["learned_mask_n800_W10_by_seed"][seed0]]).reshape(3, 13)[:, :12]
    Mlr = np.array(J["posthoc_relevance"]["learned_rel_mask_n800_by_seed"][seed0])[:, :12]
    rel = np.array(J["oracle_rel_magnitude_by_seed"][seed0])

    def draw_masks(lang):
        lb = L[lang]
        fig, axs = plt.subplots(4, 1, figsize=(3.5, 3.4), sharex=True)
        titles = [lb["M1n"], ("|oracle effect| / largest effect of the group (log$_{10}$; × = not in $M_1$)"
                              if lang == "en" else
                              "|ефект оракула| / найбільший ефект групи (log$_{10}$; × — поза $M_1$)"),
                  lb["Mhat"] + " (n = 800)", lb["Mhat_rel"] + " (n = 800, $\\tau$ = " +
                  ("0.05)" if lang == "en" else "0,05)")]
        for ax, M, t in zip(axs, (M1, rel, Ml, Mlr), titles):
            im = ax.imshow(np.log10(np.maximum(M, 1e-4)) if M is rel else M, cmap="viridis" if M is rel else "Greys",
                           vmin=-4 if M is rel else 0, vmax=0 if M is rel else 1, aspect="auto")
            ax.set_yticks(range(3))
            ax.set_yticklabels([lb["group"][g] for g in GROUPS])
            ax.set_title(t, fontsize=6.5, pad=2)
            ax.grid(False)
            if M is not rel:
                cbh = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
                cbh.ax.set_visible(False)                 # same width as the panel with a colour bar
            if M is rel:
                for i in range(3):
                    for j in range(12):
                        if M1[i, j] == 0:
                            ax.text(j, i, "×", ha="center", va="center", fontsize=6, color="w")
                cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
                cb.ax.tick_params(labelsize=5)
                cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(
                    lambda v, _: f"{v:g}".replace("-", "−") if lang == "en" else f"{v:g}".replace("-", "−")))
        axs[-1].set_xticks(range(12))
        axs[-1].set_xticklabels(CHL, fontsize=5.5)
        fig.tight_layout(h_pad=0.4)
        return fig

    save_both(draw_masks, "e3_masks")


if __name__ == "__main__":
    make_figures()
