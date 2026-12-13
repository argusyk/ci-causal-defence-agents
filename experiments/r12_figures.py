"""R12 figures (redraw from results/r12_*.csv)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import RES  # noqa: E402
from src.plotting import COLORS, L, save_both  # noqa: E402

BASES = ["P-scalar", "P-dec", "P-cm-M1", "P-cm-learned", "P-cm-oracle"]


def smooth(y, w=10):
    y = np.asarray(y, float)
    return np.array([y[max(0, i - w + 1):i + 1].mean() for i in range(len(y))])


def warmstart_figures():
    ev = pd.read_csv(RES / "r12_eval_with_e4.csv")
    ps = ev.groupby(["variant", "seed"]).return_scalar.mean().reset_index()
    cur_ws = pd.read_csv(RES / "r12_learning_curves.csv")
    cur_or = pd.read_csv(RES / "e4_learning_curves.csv")

    def draw_final(lang):
        lb = L[lang]
        fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.7))
        order = ["B2", "B1-alarm", "BC-only"] + [x for b in BASES for x in (b, b + "-ws")]
        for i, v in enumerate(order):
            d = ps[ps.variant == v]
            if d.empty:
                continue
            base = v.replace("-ws", "")
            col = COLORS[BASES.index(base)] if base in BASES else "0.5"
            m = d.return_scalar.mean()
            ax.plot([i - 0.3, i + 0.3], [m, m], color=col, lw=2.0, solid_capstyle="butt")
            ax.plot(np.full(len(d), i), d.return_scalar, "o" if not v.endswith("-ws") else "D", color=col, mec="k",
                    mew=0.3, ms=3.0)
        thr = ps[ps.variant == "B1-alarm"].return_scalar.mean() - 0.02
        ax.axhline(thr, color="0.4", lw=0.6, ls=":")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([lb["var"].get(v, v) for v in order], rotation=50, ha="right", fontsize=5.5)
        ax.set_ylabel(lb["eval_ret"])
        fig.tight_layout()
        fig.text(0.01, -0.01, lb["ws_note"], fontsize=5.0, ha="left", va="top")
        return fig
    save_both(draw_final, "r12_warmstart_final")

    def draw_curves(lang):
        lb = L[lang]
        fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.6))
        for b in ("P-scalar", "P-dec", "P-cm-M1"):
            c = COLORS[BASES.index(b)]
            for cur, v, ls in ((cur_or, b, "--"), (cur_ws, b + "-ws", "-")):
                d = cur[cur.variant == v]
                piv = d.pivot_table(index="episodes", columns="seed", values="return_mean")
                ax.plot(piv.index, smooth(piv.mean(axis=1).values), color=c, ls=ls, lw=1.0, label=lb["var"].get(v, v))
        ax.set_xlabel(lb["train_eps"])
        ax.set_ylabel(lb["ret"])
        ax.legend(fontsize=5.5, ncol=2, loc="lower right")
        fig.tight_layout()
        return fig
    save_both(draw_curves, "r12_warmstart_curves")


def kstep_figures():
    df = pd.read_csv(RES / "r12_kstep_samples.csv")
    vs = list(dict.fromkeys(df.variant))
    ps = df.groupby(["variant", "seed"])[["prim5_rho", "prim15_rho", "prim5_top", "prim15_top"]].mean().reset_index()

    def draw(lang):
        lb = L[lang]
        fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.6), sharex=True)
        x = np.arange(len(vs))
        for ax, met, chance, thr, title in ((axs[0], "rho", 0.0, 0.3, lb["rho"]), (axs[1], "top", 1 / 12, 2 / 12, lb["top"])):
            for k, (H, mk) in enumerate(((5, "o"), (15, "s"))):
                for i, v in enumerate(vs):
                    d = ps[ps.variant == v][f"prim{H}_{met}"]
                    ax.plot(np.full(len(d), i + (k - 0.5) * 0.3), d, mk, ms=2.2, color=COLORS[k], alpha=0.8,
                            label=f"H = {H}" if i == 0 else None)
            ax.axhline(chance, color="0.3", lw=0.6, ls=":")
            ax.axhline(thr, color="0.3", lw=0.6, ls="--")
            ax.set_title(title, fontsize=6.5)
            ax.set_xticks(x)
            ax.set_xticklabels([lb["var"].get(v, v) for v in vs], rotation=90, fontsize=5)
        axs[0].legend(fontsize=5.5, loc="upper right")
        fig.tight_layout()
        return fig
    save_both(draw, "r12_kstep")


if __name__ == "__main__":
    if (RES / "r12_eval_with_e4.csv").exists():
        warmstart_figures()
    if (RES / "r12_kstep_samples.csv").exists():
        kstep_figures()
