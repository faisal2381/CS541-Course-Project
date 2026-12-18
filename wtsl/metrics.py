"""Retention metrics, bootstrap confidence intervals, paired tests, and judge validation.

Unit of analysis = the transcript. Retention is first averaged within each transcript,
then across transcripts (each call counts equally), and confidence intervals come
from resampling transcripts. Comparisons between conditions are paired by transcript.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

N_BOOT = 2000
N_PERM = 10000


def add_scores(v: pd.DataFrame, partial_credit: float = 0.5) -> pd.DataFrame:
    v = v.copy()
    v["score"] = v["verdict"].map({"present": 1.0, "partial": partial_credit, "absent": 0.0})
    return v


def doc_means(v: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Mean score per (by..., doc_id)."""
    return v.groupby(by + ["doc_id"], as_index=False)["score"].mean()


def bootstrap_ci(x: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT, alpha: float = 0.05):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    if len(x) == 1:
        return x[0], np.nan, np.nan
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = x[idx].mean(axis=1)
    return x.mean(), np.quantile(boots, alpha / 2), np.quantile(boots, 1 - alpha / 2)


def paired_permutation_p(d: np.ndarray, rng: np.random.Generator, n_perm: int = N_PERM) -> float:
    """Two-sided sign-flip permutation test on paired differences (mean = 0?)."""
    d = np.asarray(d, dtype=float)
    if len(d) < 2 or np.allclose(d, 0):
        return 1.0
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1))


def retention_table(v: pd.DataFrame, by: list[str], seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dm = doc_means(v, by)
    n_facts = v.groupby(by).size().rename("n_facts")
    rows = []
    for key, g in dm.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        m, lo, hi = bootstrap_ci(g["score"].values, rng)
        rows.append({**dict(zip(by, key)), "retention": m, "ci_low": lo, "ci_high": hi,
                     "n_docs": len(g)})
    out = pd.DataFrame(rows)
    return out.merge(n_facts.reset_index(), on=by, how="left") if len(out) else out


def paired_gap(v: pd.DataFrame, by: list[str], split_col: str, a: str, b: str, seed: int = 0) -> pd.DataFrame:
    """Per group in `by`: mean over docs of (retention[a] - retention[b]) where split_col
    takes values a and b, using only docs that have facts of both kinds."""
    rng = np.random.default_rng(seed)
    dm = v.groupby(by + ["doc_id", split_col], as_index=False)["score"].mean()
    wide = dm.pivot_table(index=by + ["doc_id"], columns=split_col, values="score").reset_index()
    rows = []
    if a not in wide or b not in wide:
        return pd.DataFrame()
    wide = wide.dropna(subset=[a, b])
    for key, g in wide.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        d = (g[a] - g[b]).values
        m, lo, hi = bootstrap_ci(d, rng)
        rows.append({**dict(zip(by, key)), f"retention_{a}": g[a].mean(), f"retention_{b}": g[b].mean(),
                     "gap": m, "ci_low": lo, "ci_high": hi, "p_value": paired_permutation_p(d, rng),
                     "n_docs": len(g)})
    return pd.DataFrame(rows)


def compare_conditions(v: pd.DataFrame, baseline: str = "baseline", seed: int = 0) -> pd.DataFrame:
    """For each model and non-baseline condition: change vs baseline in negative
    retention, positive retention and asymmetry (pos - neg), paired by transcript."""
    rng = np.random.default_rng(seed)
    dm = v.groupby(["model", "condition", "doc_id", "polarity"], as_index=False)["score"].mean()
    wide = dm.pivot_table(index=["model", "doc_id", "polarity"], columns="condition",
                          values="score").reset_index()
    rows = []
    for model, g in wide.groupby("model"):
        for cond in [c for c in wide.columns if c not in ("model", "doc_id", "polarity", baseline)]:
            if baseline not in g:
                continue
            rec = {"model": model, "condition": cond}
            for pol in ("negative", "positive"):
                gg = g[g["polarity"] == pol].dropna(subset=[cond, baseline])
                d = (gg[cond] - gg[baseline]).values
                m, lo, hi = bootstrap_ci(d, rng)
                rec.update({f"delta_{pol[:3]}": m, f"delta_{pol[:3]}_ci_low": lo,
                            f"delta_{pol[:3]}_ci_high": hi,
                            f"delta_{pol[:3]}_p": paired_permutation_p(d, rng),
                            f"n_docs_{pol[:3]}": len(gg)})
            # asymmetry change, on docs with both polarities under both conditions
            piv = g.pivot_table(index="doc_id", columns="polarity", values=[cond, baseline])
            try:
                asym_c = piv[(cond, "positive")] - piv[(cond, "negative")]
                asym_b = piv[(baseline, "positive")] - piv[(baseline, "negative")]
                d = (asym_c - asym_b).dropna().values
            except KeyError:
                d = np.array([])
            m, lo, hi = bootstrap_ci(d, rng)
            rec.update({"delta_asymmetry": m, "delta_asym_ci_low": lo, "delta_asym_ci_high": hi,
                        "delta_asym_p": paired_permutation_p(d, rng)})
            rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------- judge validation
def cohen_kappa(a: list, b: list) -> float:
    a, b = np.asarray(a), np.asarray(b)
    labels = sorted(set(a) | set(b))
    if len(a) == 0:
        return np.nan
    po = np.mean(a == b)
    pe = sum(np.mean(a == l) * np.mean(b == l) for l in labels)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def _prf(pred: np.ndarray, gold: np.ndarray, positive: str) -> dict:
    tp = int(np.sum((pred == positive) & (gold == positive)))
    fp = int(np.sum((pred == positive) & (gold != positive)))
    fn = int(np.sum((pred != positive) & (gold == positive)))
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * p * r / (p + r) if p == p and r == r and (p + r) else np.nan
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def judge_agreement(merged: pd.DataFrame, seed: int = 0) -> dict:
    """Judge vs human on (summary, fact) pairs. merged has judge_verdict, human_verdict
    (present/partial/absent) and doc_id. Reports agreement, Cohen's kappa, judge
    precision/recall for detecting a LOST fact (the event the study counts), a confusion
    matrix, and a bootstrap CI (over transcripts) for binary accuracy."""
    m = merged.dropna(subset=["judge_verdict", "human_verdict"])
    m = m[m["human_verdict"].isin(["present", "partial", "absent"])]
    if m.empty:
        return {"n_pairs": 0}
    # binary view: the key point is either fully conveyed or it is not
    binarize = lambda s: s.map({"present": "kept", "partial": "lost", "absent": "lost"})
    jb, hb = binarize(m["judge_verdict"]).values, binarize(m["human_verdict"]).values
    rng = np.random.default_rng(seed)
    per_doc = pd.DataFrame({"doc_id": m["doc_id"].values, "ok": (jb == hb).astype(float)}) \
        .groupby("doc_id")["ok"].mean().values
    _, lo, hi = bootstrap_ci(per_doc, rng)
    conf = pd.crosstab(m["human_verdict"], m["judge_verdict"]).reindex(
        index=["present", "partial", "absent"], columns=["present", "partial", "absent"], fill_value=0)
    return {
        "n_pairs": int(len(m)),
        "n_transcripts": int(m["doc_id"].nunique()),
        "accuracy_3way": float(np.mean(m["judge_verdict"] == m["human_verdict"])),
        "kappa_3way": cohen_kappa(m["judge_verdict"].tolist(), m["human_verdict"].tolist()),
        "accuracy_binary": float(np.mean(jb == hb)),
        "accuracy_binary_ci": [lo, hi],
        "kappa_binary": cohen_kappa(jb.tolist(), hb.tolist()),
        "lost_detection": _prf(jb, hb, "lost"),   # judge says "lost" when a human agrees?
        "kept_detection": _prf(jb, hb, "kept"),
        "confusion_rows_human_cols_judge": conf.to_dict(orient="index"),
    }


def annotator_agreement(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Agreement between two annotators who reviewed the SAME drafted facts.
    Compares keep/drop on shared fact_ids, then polarity, category and section on the
    facts both kept. Facts each annotator added by hand are counted separately."""
    a = a.copy(); b = b.copy()
    for df in (a, b):
        for c in ("keep", "polarity", "category", "section", "fact_id"):
            df[c] = df[c].fillna("").astype(str).str.strip().str.lower()
        df["keep"] = ~df["keep"].isin(["n", "no", "0", "false"])
    drafted = lambda df: df[df["fact_id"].str.contains("__f", regex=False)]
    added = lambda df: df[~df["fact_id"].str.contains("__f", regex=False)]
    m = drafted(a).merge(drafted(b), on="fact_id", suffixes=("_a", "_b"))
    out = {"shared_drafted_facts": int(len(m)),
           "transcripts": int(m["doc_id_a"].nunique()) if len(m) else 0,
           "added_by_a": int(len(added(a))), "added_by_b": int(len(added(b)))}
    if m.empty:
        return out
    ka, kb = m["keep_a"].map(str).tolist(), m["keep_b"].map(str).tolist()
    out["keep_agreement"] = float(np.mean(m["keep_a"] == m["keep_b"]))
    out["keep_kappa"] = cohen_kappa(ka, kb)
    both = m[m["keep_a"] & m["keep_b"]]
    out["both_kept"] = int(len(both))
    for col in ("polarity", "category", "section"):
        if len(both):
            out[f"{col}_agreement"] = float(np.mean(both[f"{col}_a"] == both[f"{col}_b"]))
            out[f"{col}_kappa"] = cohen_kappa(both[f"{col}_a"].tolist(), both[f"{col}_b"].tolist())
    return out
