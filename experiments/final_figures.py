"""Final-run figures (EN + UK, 300 dpi) from the results/final_* files written by final_aggregate.py.
figures/final_e4_returns, final_e4_paired, final_e5_attribution, final_e6_adversary, final_e7_detector,
final_heldout_reds, final_e4_learning_curves."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import src.plotting as PL  # noqa: E402
from src.plotting import COLORS, L, save_both  # noqa: E402

VARIANTS = ["P-scalar", "P-dec", "P-cm-M1", "P-cm-learned", "P-cm-oracle", "P-tucker"]
BASES = ["B0", "B1-imputed", "B1-alarm", "B2"]
X = {
    "en": {"diff_ret": "paired difference in return", "vs": "vs", "heldout": "held-out", "odrift": "O-drift",
           "dev": "development reds", "learned_final": "learned red", "exploiter_E4": "exploiter of 1",
           "exploiter_ctrl": "exploiter of 2", "exploiter_co": "exploiter of 3", "heldout_all": "held-out H1-H4",
           "one_epoch": "one-epoch (E5)", "chance": "chance", "H": "H", "rho_k": "Spearman $\\rho$ (critic only)",
           "top_k": "top-channel hit", "std": "standard alarms (D2 refined)", "seeds": "seeds 3-7, mean and 95% CI",
           "blue": {"blue_E4": "1 trained vs scripted", "blue_ctrl": "2 scripted + extra", "blue_co": "3 co-trained"}},
    "uk": {"diff_ret": "парна різниця віддачі", "vs": "проти", "heldout": "відкладені", "odrift": "O-дрейф",
           "dev": "сценарії розробки", "learned_final": "навчений червоний", "exploiter_E4": "експлуататор 1",
           "exploiter_ctrl": "експлуататор 2", "exploiter_co": "експлуататор 3", "heldout_all": "відкладені H1-H4",
           "one_epoch": "одна епоха (E5)", "chance": "випадковий рівень", "H": "H",
           "rho_k": "$\\rho$ Спірмена (лише критик)", "top_k": "збіг головного каналу",
           "std": "стандартні тривоги (D2 уточнений)", "seeds": "зерна 3-7, середнє і 95% ДІ",
           "blue": {"blue_E4": "1 навчений проти сценаріїв", "blue_ctrl": "2 сценарії + додатково",
                    "blue_co": "3 спільне навчання"}},
}


def lab(lang, v):
    return L[lang]["var"].get(v, X[lang].get(v, v))


def fig_e4(R):
    ev = pd.read_csv(R / "final_e4_eval_with_baselines.csv")
    tab = pd.read_csv(R / "final_e4_table.csv").set_index("variant")
    ps = ev.groupby(["variant", "seed"]).return_scalar.mean().reset_index()
    order = [v for v in BASES + VARIANTS if v in set(ps.variant)]

    def draw(lang):
        fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.6))
        for i, v in enumerate(order):
            d = ps[ps.variant == v]
            col = "0.5" if v not in VARIANTS else COLORS[VARIANTS.index(v)]
            t = tab.loc[v]
            ax.plot([i - 0.3, i + 0.3], [t.ret_mean] * 2, color=col, lw=2.0, solid_capstyle="butt")
            ax.plot([i, i], [t.ret_ci_lo, t.ret_ci_hi], color=col, lw=0.8)
            ax.plot(np.full(len(d), i) + np.linspace(-0.12, 0.12, len(d)), d.return_scalar, "o", color=col, mec="k",
                    mew=0.3, ms=2.6)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([lab(lang, v) for v in order], rotation=40, ha="right", fontsize=6)
        ax.set_ylabel(L[lang]["eval_ret"])
        ax.axvline(len([v for v in order if v not in VARIANTS]) - 0.5, color="0.6", lw=0.6, ls=":")
        ax.set_title(X[lang]["seeds"], fontsize=7)
        fig.text(0.01, -0.02, L[lang]["oracle_note"], fontsize=5.0, ha="left", va="top")
        fig.tight_layout()
        return fig
    save_both(draw, "final_e4_returns")


def fig_e4_paired(R):
    e4 = json.loads((R / "final_e4.json").read_text(encoding="utf-8"))
    pr = e4["paired_return"]
    refs = ["B1-alarm", "B2", "P-scalar"]

    def draw(lang):
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
        for ax, ref in zip(axes, refs):
            for i, v in enumerate(VARIANTS):
                k = f"{v} - {ref}"
                if k not in pr:
                    continue
                r = pr[k]
                ax.plot([r["ci95"][0], r["ci95"][1]], [i, i], color=COLORS[i], lw=1.0)
                ax.plot(r["mean"], i, "o", color=COLORS[i], mec="k", mew=0.3, ms=3.5)
                ax.text(1.0, i, f" {r['k_pos']}/{r['n_seeds']}", transform=ax.get_yaxis_transform(), fontsize=5.5,
                        va="center")
            ax.axvline(0, color="0.3", lw=0.7)
            ax.set_title(f"{X[lang]['vs']} {lab(lang, ref)}", fontsize=7)
            ax.set_xlabel(X[lang]["diff_ret"])
        axes[0].set_yticks(range(len(VARIANTS)))
        axes[0].set_yticklabels([lab(lang, v) for v in VARIANTS], fontsize=6)
        axes[0].invert_yaxis()
        fig.tight_layout()
        return fig
    save_both(draw, "final_e4_paired")


def fig_e5(R):
    e5 = json.loads((R / "final_e5.json").read_text(encoding="utf-8"))
    one, ks = e5["one_epoch"]["seed_level"], e5["kstep"]["seed_level"]

    def draw(lang):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
        for ax, (m1, mk, ylab, ch) in zip(axes, (("top_12", "top", X[lang]["top_k"], 1 / 12),
                                                 ("rho_12", "rho", X[lang]["rho_k"], 0.0))):
            for i, v in enumerate(VARIANTS):
                for j, (key, src) in enumerate(((m1, one[v]), (f"prim5_{mk}", ks[v]), (f"prim15_{mk}", ks[v]))):
                    r = src[key]
                    if r["mean"] is None or None in r["ci95"]:
                        continue
                    x = i + (j - 1) * 0.25
                    ax.plot([x, x], r["ci95"], color=COLORS[i], lw=0.8)
                    ax.plot(x, r["mean"], ("o", "s", "^")[j], color=COLORS[i], mec="k", mew=0.3, ms=3.2)
            ax.axhline(ch, color="0.4", lw=0.7, ls="--")
            ax.set_xticks(range(len(VARIANTS)))
            ax.set_xticklabels([lab(lang, v) for v in VARIANTS], rotation=35, ha="right", fontsize=6)
            ax.set_ylabel(ylab)
        h = [plt.Line2D([], [], marker=mk, ls="", color="0.4", mec="k", mew=0.3, ms=3.5) for mk in ("o", "s", "^")]
        axes[0].legend(h, [X[lang]["one_epoch"], f"{X[lang]['H']} = 5", f"{X[lang]['H']} = 15"], fontsize=5.5,
                       loc="upper right")
        fig.tight_layout()
        return fig
    save_both(draw, "final_e5_attribution")


def fig_e6(R):
    tab = pd.read_csv(R / "final_e6_table.csv")
    classes = [c for c in ["dev", "learned_final", "exploiter_E4", "exploiter_ctrl", "exploiter_co", "heldout_all"]
               if c in set(tab.red_class)]

    def draw(lang):
        fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.6))
        for j, b in enumerate(("blue_E4", "blue_ctrl", "blue_co")):
            d = tab[tab.blue == b].set_index("red_class").reindex(classes)
            x = np.arange(len(classes)) + (j - 1) * 0.22
            ax.errorbar(x, d.ret_mean, yerr=[d.ret_mean - d.ci_lo, d.ci_hi - d.ret_mean], fmt="o", color=COLORS[j],
                        ms=3.2, lw=0.8, capsize=1.5, label=X[lang]["blue"][b])
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels([X[lang][c] for c in classes], rotation=35, ha="right", fontsize=6)
        ax.set_ylabel(L[lang]["eval_ret"])
        ax.legend(fontsize=5.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)  # above the axes: no overlap
        fig.tight_layout()
        return fig
    save_both(draw, "final_e6_adversary")


def fig_e7(R):
    tab = pd.read_csv(R / "final_e7_table.csv")
    models = ["none", "d2_original", "d2_refined", "perfect", "d2_refined_drift", "heldout_odrift"]
    pols = ["own", "refined_policy", "B2", "B1-alarm"]

    def draw(lang):
        lb = L[lang]
        names = {"own": lb["own_model"], "refined_policy": lb["refined_policy"], "B2": lb["var"]["B2"],
                 "B1-alarm": lb["var"]["B1-alarm"]}
        fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.6))
        for j, p in enumerate(pols):
            d = tab[tab.policy == p].set_index("obs_model").reindex(models)
            x = np.arange(len(models)) + (j - 1.5) * 0.15
            ax.errorbar(x, d.ret_mean, yerr=[d.ret_mean - d.ci_lo, d.ci_hi - d.ret_mean], fmt="o-", color=COLORS[j],
                        ms=3.0, lw=0.8, capsize=1.5, label=names[p])
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([lb["obs"].get(m, X[lang]["odrift"]) for m in models], rotation=35, ha="right", fontsize=6)
        ax.axvline(len(models) - 1.5, color="0.6", lw=0.6, ls=":")
        ax.set_ylabel(lb["eval_ret"])
        ax.legend(fontsize=5.5, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)  # above the axes: no overlap
        fig.tight_layout()
        return fig
    save_both(draw, "final_e7_detector")


def fig_heldout(R):
    br = pd.read_csv(R / "final_heldout_by_red.csv")
    br = br[br.condition == "std"]
    pols = ["B0", "B2", "B1-alarm"] + VARIANTS
    reds = ["H1", "H2", "H3", "H4"]

    def draw(lang):
        fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.6))
        for j, p in enumerate(pols):
            d = br[br.variant == p].set_index("red").reindex(reds)
            x = np.arange(len(reds)) + (j - (len(pols) - 1) / 2) * 0.08
            col = ("0.75", "0.45", "0.15")[j] if j < 3 else COLORS[j - 3]
            ax.errorbar(x, d.ret_mean, yerr=[d.ret_mean - d.ci_lo, d.ci_hi - d.ret_mean], fmt="o", color=col, ms=2.6,
                        lw=0.7, capsize=1.0, label=lab(lang, p))
        ax.set_xticks(range(len(reds)))
        ax.set_xticklabels(reds)
        ax.set_ylabel(L[lang]["eval_ret"])
        ax.set_title(f"{X[lang]['heldout']}; {X[lang]['std']}", fontsize=7)
        ax.legend(fontsize=5.0, ncol=3, loc="upper left")  # lower left hid B0 on H3
        fig.tight_layout()
        return fig
    save_both(draw, "final_heldout_reds")


def fig_curves(R):
    cur = pd.read_csv(R / "final_e4_learning_curves.csv")

    def sm(y, w=10):
        y = np.asarray(y, float)
        return np.array([y[max(0, i - w + 1):i + 1].mean() for i in range(len(y))])

    def draw(lang):
        fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.6))
        for c, v in zip(COLORS, VARIANTS):
            piv = cur[cur.variant == v].pivot_table(index="episodes", columns="seed", values="return_mean")
            if piv.empty:
                continue
            ax.plot(piv.index, sm(piv.mean(axis=1).values), color=c, lw=1.0, label=lab(lang, v))
            s = np.stack([sm(piv[k].values) for k in piv.columns])
            ax.fill_between(piv.index, s.min(0), s.max(0), color=c, alpha=0.10, lw=0)
        ax.set_xlabel(L[lang]["train_eps"])
        ax.set_ylabel(L[lang]["ret"])
        ax.legend(fontsize=5.5, ncol=2, loc="lower right")
        fig.tight_layout()
        return fig
    save_both(draw, "final_e4_learning_curves")


def make_all(res_dir, fig_dir=None):
    R = Path(res_dir)
    if fig_dir is not None:
        PL.FIG = Path(fig_dir)
        import src.plotting
        src.plotting.FIG = Path(fig_dir)
    for f in (fig_e4, fig_e4_paired, fig_e5, fig_e6, fig_e7, fig_heldout, fig_curves):
        try:
            f(R)
            print("figure ok:", f.__name__)
        except Exception as e:
            print("figure failed:", f.__name__, repr(e))


if __name__ == "__main__":
    make_all(Path(__file__).resolve().parents[1] / "results")
