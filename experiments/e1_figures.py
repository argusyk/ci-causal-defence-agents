"""E1 figures (redraw from results/ without recomputing): reproduction of D1 E3 S3 and throughput."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.common import RES  # noqa: E402
from src.plotting import COLORS, L, save_both  # noqa: E402

CH = ["F_G", "F_T", "F_C", "F_W", "D_G", "D_T", "D_C", "D_W", "Rc_G", "Rc_T", "Rc_C", "Rc_W"]


def fig_reproduction():
    d = np.load(RES / "e1_reproduction_traj.npz")
    t = d["t"] / 3600.0
    show = [3, 7, 11, 0]          # F_W, D_W, Rc_W, F_G

    def draw(lang):
        lb = L[lang]
        fig, axs = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True, gridspec_kw={"height_ratios": [2, 1.2]})
        for c, j in zip(COLORS, show):
            axs[0].plot(t, d["S_d1"][:, j], color=c, lw=2.2, alpha=0.35)
            axs[0].plot(t, d["S_env4"][:, j], color=c, lw=0.9, ls="--", label=f"$s_{{{CH[j].replace('_', ',')}}}$")
        axs[0].set_ylabel(lb["res"])
        axs[0].plot([], [], color="0.5", lw=2.2, alpha=0.35, label=lb["d1_ref"])
        axs[0].plot([], [], color="0.5", lw=0.9, ls="--", label=lb["twin_env"] + " (rtol $10^{-4}$)")
        axs[0].legend(ncol=2, loc="lower right", fontsize=6)
        for key, ls, lab in (("S_env6", "-", "rtol $10^{-6}$"), ("S_env4", "--", "rtol $10^{-4}$")):
            e = np.abs(d[key] - d["S_d1"]).max(axis=1)
            axs[1].semilogy(t, np.maximum(e, 1e-16), ls=ls, color="k", lw=0.9, label=lab)
        axs[1].set_ylabel("max$_{ij}$ " + lb["abs_diff"])
        axs[1].set_xlabel(lb["time_h"])
        axs[1].legend(fontsize=6)
        fig.tight_layout()
        return fig

    save_both(draw, "e1_reproduction")


def fig_throughput():
    p = RES / "e1_throughput.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = d["timing"]
    deltas = sorted({r["Delta"] for r in rows})

    def draw(lang):
        lb = L[lang]
        fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.5))
        for c, D in zip(COLORS, deltas):
            rr = sorted([r for r in rows if r["Delta"] == D], key=lambda r: r["w"])
            ax.plot([r["w"] for r in rr], [r["episodes_per_s"] for r in rr], "o-", color=c, ms=3,
                    label=f"$\\Delta$ = {int(D)} " + ("с" if lang == "uk" else "s"))
        ax.set_xlabel(lb["workers"])
        ax.set_ylabel(lb["eps_per_s"])
        ax.legend(fontsize=6)
        fig.tight_layout()
        return fig

    save_both(draw, "e1_throughput")


if __name__ == "__main__":
    fig_reproduction()
    fig_throughput()
