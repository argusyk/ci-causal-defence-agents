"""E7 figure: return under each observation model (redraw from results/e7_eval_episodes.csv)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import RES  # noqa: E402
from src.plotting import COLORS, L, save_both  # noqa: E402

MODELS = ["none", "d2_original", "d2_refined", "perfect", "d2_refined_drift"]
SERIES = ["own", "refined_policy", "B2", "B1-alarm"]


def make_figures():
    df = pd.read_csv(RES / "e7_eval_episodes.csv")
    ps = df.groupby(["obs_model", "variant", "seed"]).return_scalar.mean().reset_index()

    def draw(lang):
        lb = L[lang]
        import json
        V = json.loads((RES / "e6_config.json").read_text(encoding="utf-8"))["blue_variant"]
        vn = lb["var"].get(V, V)
        lab = {"own": f"{vn}, {lb['own_model']}", "refined_policy": f"{vn}, {lb['refined_policy']}",
               "B2": lb["pol"]["B2"],
               "B1-alarm": lb["pol"]["B1-alarm"]}
        fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.8))
        x = np.arange(len(MODELS))
        w = 0.2
        series = [v for v in SERIES if v in set(ps.variant)]
        for i, sname in enumerate(series):
            d = ps[ps.variant == sname]
            m = d.groupby("obs_model").return_scalar.mean().reindex(MODELS)
            lo = d.groupby("obs_model").return_scalar.min().reindex(MODELS)
            hi = d.groupby("obs_model").return_scalar.max().reindex(MODELS)
            ax.errorbar(x + (i - (len(series) - 1) / 2) * w, m, yerr=[m - lo, hi - m], fmt="o", ms=3.2,
                        color=COLORS[i], mec="k", mew=0.3, elinewidth=0.6, capsize=1.2, label=lab[sname])
        for v, ls in (("B1", "--"), ("B1-imputed", ":")):          # oracle-informed references
            d = ps[(ps.variant == v) & (ps.obs_model == "perfect")]
            if len(d):
                ax.axhline(d.return_scalar.mean(), color="0.3", lw=0.7, ls=ls, label=lb["var"][v])
        ax.set_xticks(x)
        ax.set_xticklabels([lb["obs"][m] for m in MODELS], rotation=25, ha="right", fontsize=6)
        ax.set_ylabel(lb["eval_ret"])
        ax.legend(fontsize=5.0, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
        fig.tight_layout()
        fig.text(0.01, -0.01, lb["oracle_note"], fontsize=4.5, ha="left", va="top")
        return fig
    save_both(draw, "e7_detector")


if __name__ == "__main__":
    make_figures()
