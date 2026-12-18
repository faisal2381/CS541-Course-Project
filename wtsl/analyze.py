"""Turn judgments into the paper's tables and figures, and validate the judge."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

from .facts import load_gold
from .judge import verdicts_table
from .metrics import (add_scores, annotator_agreement, compare_conditions, judge_agreement,
                      paired_gap, retention_table)
from .plots import plot_categories, plot_conditions, plot_h1, plot_h2
from .utils import read_jsonl


def _md(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_(no data)_\n"
    return df.round(3).to_markdown(index=False) + "\n"


def _compact_fixes(t: pd.DataFrame) -> pd.DataFrame:
    """One readable row per (model, condition): 'delta [95% CI] (p)'."""
    if t is None or t.empty:
        return t
    fmt = lambda m, lo, hi, p: f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}] (p={p:.3f})"
    return pd.DataFrame({
        "model": t["model"], "condition": t["condition"],
        "negative retention change": [fmt(*r) for r in t[["delta_neg", "delta_neg_ci_low", "delta_neg_ci_high", "delta_neg_p"]].values],
        "positive retention change": [fmt(*r) for r in t[["delta_pos", "delta_pos_ci_low", "delta_pos_ci_high", "delta_pos_p"]].values],
        "asymmetry change": [fmt(*r) for r in t[["delta_asymmetry", "delta_asym_ci_low", "delta_asym_ci_high", "delta_asym_p"]].values],
    })


def analyze(cfg: dict, paths: dict) -> dict:
    res_dir = Path(paths["results_dir"]); res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(paths["figures_dir"])
    gold = load_gold(paths["gold_csv"])
    v = verdicts_table(read_jsonl(paths["judgments"]), gold)
    if v.empty:
        raise SystemExit("No judgments found. Run the 'judge' step first.")
    v = add_scores(v, float(cfg.get("analysis", {}).get("partial_credit", 0.5)))
    seed = int(cfg.get("analysis", {}).get("seed", 0))
    base = v[v["condition"] == "baseline"]
    neg_base = base[base["polarity"] == "negative"]

    tables = {
        "retention_overall": retention_table(v, ["model", "condition", "polarity"], seed),
        "h1_asymmetry_baseline": paired_gap(base, ["model"], "polarity", "positive", "negative", seed),
        "neg_by_category_baseline": retention_table(neg_base, ["model", "category"], seed),
        "neg_by_section_baseline": retention_table(neg_base, ["model", "section"], seed),
        "h2_prepared_minus_qa_baseline": paired_gap(neg_base, ["model"], "section", "prepared", "qa", seed),
        "fixes_vs_baseline": compare_conditions(v, "baseline", seed),
        "neg_by_category_all_conditions": retention_table(v[v["polarity"] == "negative"],
                                                          ["model", "condition", "category"], seed),
    }

    # summary length check: the fixes must not win by writing more
    summ = pd.DataFrame(read_jsonl(paths["summaries"]))
    if not summ.empty:
        tables["summary_lengths"] = (summ.groupby(["model", "condition"])
                                     .agg(mean_words=("n_words", "mean"), mean_raw_words=("raw_words", "mean"),
                                          truncated_share=("truncated", "mean"), n=("n_words", "size"))
                                     .reset_index())

    # dataset description
    per_doc = gold.groupby("doc_id").agg(n_facts=("fact_id", "size"),
                                         n_neg=("polarity", lambda s: (s == "negative").sum()),
                                         n_qa=("section", lambda s: (s == "qa").sum()))
    tables["dataset"] = pd.DataFrame([{
        "transcripts": len(per_doc), "facts": int(per_doc["n_facts"].sum()),
        "negative_facts": int(per_doc["n_neg"].sum()),
        "facts_from_qa": int(per_doc["n_qa"].sum()),
        "facts_per_transcript": per_doc["n_facts"].mean(),
    }])
    tables["dataset_categories"] = (gold.groupby(["polarity", "category", "section"]).size()
                                    .rename("n").reset_index())

    for name, t in tables.items():
        if t is not None and not t.empty:
            t.to_csv(res_dir / f"{name}.csv", index=False)

    plot_h1(tables["retention_overall"].query("condition == 'baseline'"), fig_dir)
    plot_categories(tables["neg_by_category_baseline"], fig_dir)
    plot_h2(tables["neg_by_section_baseline"], fig_dir)
    plot_conditions(tables["retention_overall"], fig_dir, "negative")
    plot_conditions(tables["retention_overall"], fig_dir, "positive")

    banner = (["> **PRELIMINARY:** labels are unreviewed LLM drafts (--use-drafts). "
               "Do not report these numbers as final.\n"]
              if cfg.get("analysis", {}).get("preliminary") else [])
    lines = ["# Results\n", *banner,
             "Retention = share of labeled facts the summary conveys (present = 1, partial = "
             f"{cfg.get('analysis', {}).get('partial_credit', 0.5)}, absent = 0), averaged per transcript "
             "then across transcripts. CIs: 95% bootstrap over transcripts. p: paired sign-flip "
             "permutation test.\n",
             "## Dataset\n", _md(tables["dataset"]),
             "## H1: positive vs negative retention (baseline)\n",
             "`gap` = positive minus negative retention. H1 predicts gap > 0.\n",
             _md(tables["h1_asymmetry_baseline"]),
             "## Negative retention by category (baseline)\n", _md(tables["neg_by_category_baseline"]),
             "## H2: prepared remarks vs analyst Q&A (negative facts, baseline)\n",
             "`gap` = prepared minus Q&A retention. H2 predicts gap > 0.\n",
             _md(tables["h2_prepared_minus_qa_baseline"]),
             "## Fixes vs baseline (H3)\n",
             "Changes are condition minus baseline, as mean [95% CI] (p). A good fix raises "
             "negative retention without lowering positive retention much, and shrinks the "
             "asymmetry (negative change).\n",
             _md(_compact_fixes(tables["fixes_vs_baseline"])),
             "Full columns (CIs, p-values, n) are in `fixes_vs_baseline.csv`.\n",
             "## Summary lengths\n", _md(tables.get("summary_lengths"))]
    for name, title in (("annotator_agreement.json", "Annotator agreement"),
                        ("judge_validation.json", "Judge vs human")):
        f = res_dir / name
        lines += [f"## {title}\n", "```json\n" + (f.read_text() if f.exists() else
                  "not run yet") + "\n```\n"]
    (res_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote tables to {res_dir}/, figures to {fig_dir}/, summary to {res_dir / 'results.md'}")
    return tables


# --------------------------------------------------------- judge validation
def export_validation(cfg: dict, paths: dict, n_summaries: int = 20, seed: int = 7) -> str:
    """Write a CSV for humans to label: one row per (summary, fact), judge verdict hidden."""
    gold = load_gold(paths["gold_csv"])
    judgments = read_jsonl(paths["judgments"])
    summaries = {(s["doc_id"], s["model"], s["condition"]): s["summary"]
                 for s in read_jsonl(paths["summaries"])}
    rng = random.Random(seed)
    # spread the sample over transcripts and conditions
    rng.shuffle(judgments)
    picked, seen_docs = [], set()
    for j in judgments:
        if j["doc_id"] not in seen_docs or len(seen_docs) >= n_summaries:
            picked.append(j); seen_docs.add(j["doc_id"])
        if len(picked) >= n_summaries:
            break
    facts = gold.set_index("fact_id")
    rows = []
    for k, j in enumerate(picked, 1):
        summary = summaries.get((j["doc_id"], j["model"], j["condition"]), "")
        fids = list(j["verdicts"].keys())
        rng.shuffle(fids)
        for fid in fids:
            if fid in facts.index:
                rows.append({"pair_id": f"S{k:02d}__{fid}", "summary_no": k, "doc_id": j["doc_id"],
                             "model": j["model"], "condition": j["condition"], "summary": summary,
                             "fact_id": fid, "fact": facts.at[fid, "fact"], "human_verdict": ""})
    out = Path(paths["validation_template"])
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {len(rows)} pairs from {len(picked)} summaries to {out}.\n"
          "Fill human_verdict with present / partial / absent (without looking at the judge's "
          "output), save it, then run: python -m wtsl.cli validate-judge --file <that file>")
    return str(out)


def score_validation(paths: dict, filled_csv: str) -> dict:
    human = pd.read_csv(filled_csv, dtype=str).fillna("")
    human["human_verdict"] = human["human_verdict"].str.strip().str.lower()
    jv = []
    for j in read_jsonl(paths["judgments"]):
        for fid, v in j["verdicts"].items():
            jv.append({"doc_id": j["doc_id"], "model": j["model"], "condition": j["condition"],
                       "fact_id": fid, "judge_verdict": v})
    merged = human.merge(pd.DataFrame(jv), on=["doc_id", "model", "condition", "fact_id"], how="left")
    stats = judge_agreement(merged)
    res_dir = Path(paths["results_dir"]); res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "judge_validation.json").write_text(_dumps(stats))
    merged.to_csv(res_dir / "judge_validation_merged.csv", index=False)
    print(_dumps(stats))
    print("Report: binary accuracy [CI], kappa, and precision/recall for detecting a lost fact. "
          "Rule of thumb: kappa >= 0.6 is substantial agreement.")
    return stats


def score_annotators(paths: dict, a_csv: str, b_csv: str) -> dict:
    """Inter-annotator agreement on the calibration transcripts both of you reviewed."""
    a = pd.read_csv(a_csv, dtype=str).fillna("")
    b = pd.read_csv(b_csv, dtype=str).fillna("")
    shared = set(a["doc_id"]) & set(b["doc_id"])
    stats = annotator_agreement(a[a["doc_id"].isin(shared)], b[b["doc_id"].isin(shared)])
    res_dir = Path(paths["results_dir"]); res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "annotator_agreement.json").write_text(_dumps(stats))
    print(_dumps(stats))
    return stats


def _dumps(obj) -> str:
    return json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
