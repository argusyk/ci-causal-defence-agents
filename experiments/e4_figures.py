"""E4 figures (redraw from results/e4_learning_curves.csv and e4_eval_with_baselines.csv)."""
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
BASES = ["B0", "B1", "B1-imputed", "B1-alarm", "B2"]


def smooth(y, w=10):
    y = np.asarray(y, float)
    return np.array([y[max(0, i - w + 1):i + 1].mean() for i in range(len(y))])


def curves_figure(cur, name, variants, bases_ret=None):
    def draw(lang):
        lb = L[lang]
        fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.6))
        for c, v in zip(COLORS, variants):
            d = cur[cur.variant == v]
            if d.empty:
                continue
            piv = d.pivot_table(index="episodes", columns="seed", values="return_mean")
            m = smooth(piv.mean(axis=1).values)
            ax.plot(piv.index, m, color=c, lw=1.0, label=lb["var"].get(v, v))
            if piv.shape[1] > 1:
                sm = np.stack([smooth(piv[s].values) for s in piv.columns])
                ax.fill_between(piv.index, sm.min(0), sm.max(0), color=c, alpha=0.12, lw=0)
        if bases_ret:
            for (b, val), ls in zip(bases_ret.items(), (":", "--", "-.")):
                ax.axhline(val, color="0.35", lw=0.7, ls=ls)
                ax.text(ax.get_xlim()[1] if False else 0.99, val, " " + lb["var"].get(b, b), color="0.35",
                        fontsize=5.5, va="bottom", ha="right", transform=ax.get_yaxis_transform())
        ax.set_xlabel(lb["train_eps"])
        ax.set_ylabel(lb["ret"])
        ax.legend(fontsize=5.5, ncol=2, loc="lower right")
        fig.tight_layout()
        return fig
    save_both(draw, name)


def make_figures():
    cur = pd.read_csv(RES / "e4_learning_curves.csv")
    ev = pd.read_csv(RES / "e4_eval_with_baselines.csv")
    curves_figure(cur, "e4_learning_curves", VARIANTS)
    pil = []
    for v in ("P-scalar", "P-dec"):          # seed-0 pilot to 3200 episodes (setting 3; ROUNDS R6-R7)
        f = RES / "e4_pilot_hp3" / f"{v}_seed0" / "history.csv"
        if f.exists():
            pil.append(pd.read_csv(f).assign(variant=v, seed=0))
    if pil:
        pc = pd.concat(pil, ignore_index=True)
        pc.to_csv(RES / "e4_pilot_curves.csv", index=False)
        curves_figure(pc, "e4_pilot_curves", ["P-scalar", "P-dec"])
    per_seed = ev.groupby(["variant", "seed"]).return_scalar.mean().reset_index()
    order = [v for v in BASES + VARIANTS if v in set(per_seed.variant)]

    def draw_final(lang):
        lb = L[lang]
        fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.5))
        for i, v in enumerate(order):
            d = per_seed[per_seed.variant == v]
            col = "0.5" if v in BASES else COLORS[VARIANTS.index(v)]
            m = d.return_scalar.mean()
            ax.plot([i - 0.3, i + 0.3], [m, m], color=col, lw=2.0, solid_capstyle="butt")
            ax.plot(np.full(len(d), i), d.return_scalar, "o", color=col, mec="k", mew=0.3, ms=3.0)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([lb["var"].get(v, v) for v in order], rotation=40, ha="right", fontsize=6)
        ax.set_ylabel(lb["eval_ret"])
        ax.axvline(len([v for v in order if v in BASES]) - 0.5, color="0.6", lw=0.6, ls=":")
        fig.text(0.01, -0.02, lb["oracle_note"], fontsize=5.0, ha="left", va="top")
        fig.tight_layout()
        return fig
    save_both(draw_final, "e4_final_returns")


if __name__ == "__main__":
    make_figures()
