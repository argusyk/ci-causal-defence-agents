"""Figure helpers: every figure is drawn twice (EN / UK) by the same function and saved as
figures/<name>_en.png and figures/<name>_uk.png (300 dpi, one-column width ~ 3.5 in by default).
UK figures use a decimal comma (tick labels) and Ukrainian labels; ``uk_check`` reports leftover English words."""
from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from .common import FIG

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.grid": True,
    "grid.alpha": 0.3, "grid.linewidth": 0.5, "lines.linewidth": 1.2, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 300, "figure.dpi": 100,
})
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]

L = {
    "en": {
        "crit": {"F": "F", "D": "D", "Rc": "Rc"},
        "sub": {"G": "G", "T": "T", "C": "C", "W": "W"},
        "group": {"LAA": "LAA", "GOV": "GOV", "PLC": "PLC"},
        "time_h": "time, h", "res": "resilience $s_{ij}$", "abs_diff": "$|\\Delta s|$",
        "workers": "worker processes $w$", "eps_per_s": "episodes per second",
        "speedup": "speed-up", "ideal": "ideal", "twin_env": "D3 environment", "d1_ref": "D1 reference",
        "loss_sum": "total resilience loss $\\sum_{ij} L_{ij}$", "loss_sum_short": "total loss $\\sum L_{ij}$", "cost": "blue cost",
        "red": {"S1": "S1", "S2": "S2", "S3": "S3", "random": "random", "switcher": "switcher"},
        "pol": {"B0": "B0 no defence", "B1": "B1 adaptive (D1; oracle-informed, not observable)", "B2": "B2 playbook",
                "B1-alarm": "B1-alarm (alarm-driven)", "B1-managed": "B1 on managed groups (oracle)"},
        "n_ep": "interventional episodes $n$", "shd": "SHD to true mask", "prec": "precision",
        "rec": "recall", "true_mask": "structural mask (first order)", "shd_s": "SHD", "edges": "edges (12 channels)", "vs_M1": "learned vs structural $M_1$", "vs_or": "learned vs oracle (significance)", "vs_rel": "relevance-filtered vs oracle, $\\tau$ = 0.05 (post hoc)", "Mhat": "learned (significance)", "Mhat_rel": "learned, relevance-filtered", "Mrel": "oracle, relevance-filtered", "M1n": "structural $M_1$", "learned": "learned mask",
        "channel": "channel", "action_group": "action group", "effect": "effect size",
        "delta": "decision epoch $\\Delta$",
        "cost_ch": "cost",
        "var": {"P-scalar": "P-scalar", "P-dec": "P-dec", "P-cm-M1": "P-cm-M1", "P-cm-learned": "P-cm-learned",
                "P-cm-oracle": "P-cm-oracle", "P-tucker": "P-tucker", "B0": "B0", "B1": "B1 (oracle-informed)*",
                "B1-imputed": "B1 (oracle-inf., imputed cost)*", "B2": "B2", "B1-alarm": "B1-alarm",
                "B1-managed": "B1-managed*"},
        "train_eps": "training episodes", "ret": "scalar return", "eval_ret": "evaluation return",
        "rho": "Spearman $\\rho$", "sign": "sign agreement", "top": "top-channel agreement",
        "obs": {"none": "none", "d2_original": "D2 original", "d2_refined": "D2 refined", "perfect": "perfect",
                "d2_refined_drift": "drift (FPR)"},
        "obsmodel": "observation model", "blue_tr": {"E4": "trained vs scripted", "ctrl": "scripted + extra",
                                                     "co": "co-trained"},
        "vs_red": "evaluation red", "learned_red": "learned red", "exploiter": "exploiter",
        "own_model": "trained under the model", "refined_policy": "trained under D2 refined",
    },
    "uk": {
        "crit": {"F": "F", "D": "D", "Rc": "Rc"},
        "sub": {"G": "G", "T": "T", "C": "C", "W": "W"},
        "group": {"LAA": "АН", "GOV": "РТ", "PLC": "ПЛК"},
        "time_h": "час, год", "res": "резильєнтність $s_{ij}$", "abs_diff": "$|\\Delta s|$",
        "workers": "кількість процесів $w$", "eps_per_s": "епізодів за секунду",
        "speedup": "прискорення", "ideal": "ідеальне", "twin_env": "середовище D3", "d1_ref": "еталон D1",
        "loss_sum": "сумарна втрата резильєнтності $\\sum_{ij} L_{ij}$", "loss_sum_short": "сумарна втрата $\\sum L_{ij}$", "cost": "витрати захисту",
        "red": {"S1": "S1", "S2": "S2", "S3": "S3", "random": "випадкова", "switcher": "перемикач"},
        "pol": {"B0": "B0 без захисту", "B1": "B1 адаптивний (D1; з оракулом, неспостережний)", "B2": "B2 регламент",
                "B1-alarm": "B1-тривога (за тривогами)", "B1-managed": "B1 на керованих групах (оракул)"},
        "n_ep": "кількість інтервенційних епізодів $n$", "shd": "SHD до істинної маски",
        "prec": "точність", "rec": "повнота", "true_mask": "структурна маска (перший порядок)", "shd_s": "SHD", "edges": "ребер (12 каналів)", "vs_M1": "навчена до структурної $M_1$", "vs_or": "навчена до оракула (значущість)", "vs_rel": "з фільтром релевантності до оракула, $\\tau$ = 0,05 (апостеріорно)", "Mhat": "навчена (значущість)", "Mhat_rel": "навчена з фільтром релевантності", "Mrel": "оракул з фільтром релевантності", "M1n": "структурна $M_1$",
        "learned": "навчена маска", "channel": "канал", "action_group": "група дій",
        "effect": "величина ефекту", "delta": "епоха рішення $\\Delta$",
        "cost_ch": "витрати",
        "var": {"P-scalar": "P-скал", "P-dec": "P-розкл", "P-cm-M1": "P-пм-M1", "P-cm-learned": "P-пм-навч",
                "P-cm-oracle": "P-пм-оракул", "P-tucker": "P-Такер", "B0": "B0", "B1": "B1 (з оракулом)*",
                "B1-imputed": "B1 (оракул, умовна вартість)*", "B2": "B2", "B1-alarm": "B1-тривога",
                "B1-managed": "B1-керовані*"},
        "train_eps": "навчальні епізоди", "ret": "скалярна віддача", "eval_ret": "віддача на оцінюванні",
        "rho": "$\\rho$ Спірмена", "sign": "збіг знаків", "top": "збіг головного каналу",
        "obs": {"none": "без детектора", "d2_original": "D2 початковий", "d2_refined": "D2 уточнений",
                "perfect": "ідеальний", "d2_refined_drift": "дрейф (хибні тривоги)"},
        "obsmodel": "модель спостереження", "blue_tr": {"E4": "навчений проти сценаріїв",
                                                        "ctrl": "сценарії + додатково", "co": "спільне навчання"},
        "vs_red": "червоний на оцінюванні", "learned_red": "навчений червоний", "exploiter": "експлуататор",
        "own_model": "навчений за цією моделлю", "refined_policy": "навчений за D2 уточненим",
    },
}


for _b, _uk in (("P-scalar", "P-скал"), ("P-dec", "P-розкл"), ("P-cm-M1", "P-пм-M1"), ("P-cm-learned", "P-пм-навч"),
                ("P-cm-oracle", "P-пм-оракул")):
    L["en"]["var"][_b + "-ws"] = _b + "-ws"
    L["uk"]["var"][_b + "-ws"] = _uk + "-тс"
L["en"]["var"]["BC-only"] = "BC only (clone of B2)"
L["uk"]["var"]["BC-only"] = "лише клонування B2"
L["en"]["ws_note"] = "-ws: warm start by behaviour cloning of the observable rule (B2), then PPO"
L["uk"]["ws_note"] = "-тс: теплий старт клонуванням спостережного правила (B2), далі PPO"
L["en"]["horizon"] = "horizon H"
L["uk"]["horizon"] = "горизонт H"
L["en"]["oracle_note"] = "* oracle-informed rule: driven by the true compromise $c_a$, not observable by any blue policy"
L["uk"]["oracle_note"] = "* правило з оракулом: керується справжнім рівнем компрометації $c_a$, недоступним жодній політиці захисника"


class CommaFormatter(mticker.ScalarFormatter):
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def comma_axes(fig):
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), mticker.ScalarFormatter):
                f = CommaFormatter()
                f.set_useOffset(False)
                axis.set_major_formatter(f)


_EN_WORDS = re.compile(r"\b(the|time|loss|episode|workers?|speed|mask|learned|true|cost|channel|random|"
                       r"resilience|reference|environment|ideal|precision|recall|effect)\b", re.I)


def uk_check(fig, name):
    texts = []
    for ax in fig.axes:
        texts += [ax.get_xlabel(), ax.get_ylabel(), ax.get_title()]
        texts += [t.get_text() for t in ax.get_xticklabels() + ax.get_yticklabels()]
        leg = ax.get_legend()
        if leg:
            texts += [t.get_text() for t in leg.get_texts()]
        texts += [t.get_text() for t in ax.texts]
    texts += [t.get_text() for t in fig.texts]
    bad = [t for t in texts if _EN_WORDS.search(t)]
    if bad:
        print(f"[uk-check] {name}: possible English: {bad[:5]}")


def save_both(draw, name):
    """draw(lang) -> Figure; saves figures/<name>_{en,uk}.png."""
    out = []
    for lang in ("en", "uk"):
        fig = draw(lang)
        if lang == "uk":
            fig.canvas.draw()
            comma_axes(fig)
            uk_check(fig, name)
        p = FIG / f"{name}_{lang}.png"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        out.append(p)
    return out
