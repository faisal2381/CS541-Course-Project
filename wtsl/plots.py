"""Figures for the slides and the report (PNG + PDF). Every figure has a matching CSV
table in outputs/results/, and every bar carries its value label."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Colorblind-checked categorical order (validated: CVD-safe adjacent pairs).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
POS_COLOR, NEG_COLOR = SERIES[0], SERIES[1]
TEXT, MUTED, GRID = "#1b2430", "#5b6470", "#e6e6e6"

PRETTY = {
    "baseline": "Baseline", "m1_require_risks": "M1: require risks",
    "m2_two_pass": "M2: two-pass", "m3_split_sections": "M3: split Q&A",
    "guidance_cut": "Guidance cut", "revenue_margin_miss": "Revenue/margin miss",
    "segment_weakness": "Segment weakness", "new_risk_headwind": "New risk/headwind",
    "other_negative": "Other negative", "prepared": "Prepared remarks", "qa": "Analyst Q&A",
    "positive": "Positive facts", "negative": "Negative facts",
}


def _style(ax, title: str, ylabel: str = "Retention (share of facts kept)"):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=30)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=10)
    ax.set_ylim(0, 1.12)                      # headroom for value labels
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=9, length=0)


def _grouped_bars(ax, groups: list[str], series: list[str], values: dict, cis: dict, colors: list[str]):
    n = len(series)
    width = min(0.8 / n, 0.32)
    x = np.arange(len(groups))
    for i, s in enumerate(series):
        offs = x + (i - (n - 1) / 2) * (width + 0.02)
        vals = [values.get((g, s), np.nan) for g in groups]
        lo = [cis.get((g, s), (np.nan, np.nan))[0] for g in groups]
        hi = [cis.get((g, s), (np.nan, np.nan))[1] for g in groups]
        ax.bar(offs, vals, width, color=colors[i % len(colors)], label=PRETTY.get(s, s),
               edgecolor="white", linewidth=1.5)
        err = np.array([[v - l if np.isfinite(l) else 0 for v, l in zip(vals, lo)],
                        [h - v if np.isfinite(h) else 0 for v, h in zip(vals, hi)]])
        ax.errorbar(offs, vals, yerr=np.nan_to_num(err), fmt="none", ecolor="#444444",
                    elinewidth=1, capsize=3)
        for xo, v, h in zip(offs, vals, hi):
            if np.isfinite(v):
                top = h if np.isfinite(h) else v
                ax.text(xo, top + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels([PRETTY.get(g, g) for g in groups])
    if n > 1:
        # legend in its own row between title and plot, never over the bars
        ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0),
                  ncol=min(n, 4), handlelength=1.2, borderaxespad=0.2)


def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", dpi=200)
    fig.savefig(out_dir / f"{name}.pdf")
    plt.close(fig)


def _vc(tbl: pd.DataFrame, gcol: str, scol: str):
    values = {(r[gcol], r[scol]): r["retention"] for _, r in tbl.iterrows()}
    cis = {(r[gcol], r[scol]): (r["ci_low"], r["ci_high"]) for _, r in tbl.iterrows()}
    return values, cis


def plot_h1(tbl: pd.DataFrame, out_dir: Path):
    """tbl: retention by model x polarity (baseline)."""
    if tbl.empty:
        return
    models = sorted(tbl["model"].unique())
    values, cis = _vc(tbl, "model", "polarity")
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(models) + 2), 4.2))
    _grouped_bars(ax, models, ["positive", "negative"], values, cis, [POS_COLOR, NEG_COLOR])
    _style(ax, "H1: positive vs negative fact retention (baseline)")
    _save(fig, out_dir, "fig1_h1_pos_vs_neg")


def plot_categories(tbl: pd.DataFrame, out_dir: Path):
    """tbl: negative retention by model x category (baseline)."""
    if tbl.empty:
        return
    cats = [c for c in ["guidance_cut", "revenue_margin_miss", "segment_weakness",
                        "new_risk_headwind", "other_negative"] if c in set(tbl["category"])]
    models = sorted(tbl["model"].unique())
    values, cis = _vc(tbl, "category", "model")
    fig, ax = plt.subplots(figsize=(max(6, 1.7 * len(cats) + 1), 4))
    _grouped_bars(ax, cats, models, values, cis, SERIES)
    _style(ax, "Negative-fact retention by category (baseline)")
    _save(fig, out_dir, "fig2_neg_by_category")


def plot_h2(tbl: pd.DataFrame, out_dir: Path):
    """tbl: negative retention by model x section (baseline)."""
    if tbl.empty or tbl["section"].nunique() < 2:
        return
    models = sorted(tbl["model"].unique())
    values, cis = _vc(tbl, "model", "section")
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(models) + 2), 4.2))
    _grouped_bars(ax, models, ["prepared", "qa"], values, cis, [SERIES[0], SERIES[1]])
    _style(ax, "H2: negative facts from prepared remarks vs Q&A (baseline)")
    _save(fig, out_dir, "fig3_h2_prepared_vs_qa")


def plot_conditions(tbl: pd.DataFrame, out_dir: Path, polarity: str):
    """tbl: retention by model x condition for one polarity."""
    t = tbl[tbl["polarity"] == polarity]
    if t.empty:
        return
    order = [c for c in ["baseline", "m1_require_risks", "m2_two_pass", "m3_split_sections"]
             if c in set(t["condition"])]
    models = sorted(t["model"].unique())
    values, cis = _vc(t, "condition", "model")
    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(order) + 1), 4))
    _grouped_bars(ax, order, models, values, cis, SERIES)
    word = "Negative" if polarity == "negative" else "Positive"
    _style(ax, f"{word}-fact retention by condition (equal length)")
    _save(fig, out_dir, f"fig4_conditions_{polarity}")
