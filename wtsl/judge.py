"""Decide, for every (summary, labeled fact) pair, whether the summary conveys the fact.

The judge sees one summary plus all labeled facts for that transcript (positive and
negative mixed, in a fixed shuffled order, with no polarity labels), and returns
present / partial / absent for each fact.
"""
from __future__ import annotations

import random
import zlib

import pandas as pd
from tqdm import tqdm

from .llm import LLM
from .prompts import JUDGE, JUDGE_SYSTEM
from .utils import append_jsonl, extract_json, read_jsonl

VERDICTS = ("present", "partial", "absent")


def judge_summary(judge: LLM, summary: str, facts: pd.DataFrame, seed: int = 0) -> dict[str, str]:
    rows = list(facts[["fact_id", "fact"]].itertuples(index=False))
    random.Random(seed).shuffle(rows)  # hide polarity/category ordering from the judge
    # short local ids keep the prompt compact and reduce copy errors
    local = {f"F{i+1}": fid for i, (fid, _) in enumerate(rows)}
    listing = "\n".join(f"[F{i+1}] {text}" for i, (_, text) in enumerate(rows))
    out = judge.complete(JUDGE.format(summary=summary, facts=listing), JUDGE_SYSTEM, task="judge")
    parsed = extract_json(out)
    results = parsed.get("results", parsed) if isinstance(parsed, dict) else parsed
    verdicts = {}
    for r in results:
        lid = str(r.get("id", "")).strip().strip("[]")
        v = str(r.get("verdict", "")).lower().strip()
        if lid in local and v in VERDICTS:
            verdicts[local[lid]] = v
    return verdicts


def run_judging(cfg: dict, summaries: list[dict], gold: pd.DataFrame, judge: LLM, out_path: str) -> pd.DataFrame:
    done = {(r["doc_id"], r["model"], r["condition"]) for r in read_jsonl(out_path)}
    facts_by_doc = {d: g for d, g in gold.groupby("doc_id")}
    todo = [s for s in summaries if (s["doc_id"], s["model"], s["condition"]) not in done
            and s["doc_id"] in facts_by_doc]
    print(f"{len(done)} summaries already judged; {len(todo)} to judge with {judge.spec.name}.")
    n_missing = 0
    for s in tqdm(todo, desc="Judging"):
        facts = facts_by_doc[s["doc_id"]]
        try:
            # stable seed (Python's hash() changes between runs and would break the cache)
            v = judge_summary(judge, s["summary"], facts, seed=zlib.crc32(s["doc_id"].encode()))
        except Exception as e:
            print(f"  ! judge failed on {s['model']}/{s['condition']}/{s['doc_id']}: {e!r}")
            continue
        missing = [f for f in facts["fact_id"] if f not in v]
        n_missing += len(missing)
        append_jsonl(out_path, {"doc_id": s["doc_id"], "model": s["model"],
                                "condition": s["condition"], "judge": judge.spec.name,
                                "verdicts": v, "missing": missing})
    if n_missing:
        print(f"  WARNING: judge returned no verdict for {n_missing} fact-summary pairs (excluded).")
    return verdicts_table(read_jsonl(out_path), gold)


def verdicts_table(judgments: list[dict], gold: pd.DataFrame) -> pd.DataFrame:
    """Long table: one row per (model, condition, fact) with its verdict."""
    meta = gold.set_index("fact_id")[["doc_id", "polarity", "category", "section"]]
    rows = []
    for j in judgments:
        for fid, v in j["verdicts"].items():
            if fid in meta.index:
                rows.append({"model": j["model"], "condition": j["condition"], "fact_id": fid,
                             "verdict": v, **meta.loc[fid].to_dict()})
    return pd.DataFrame(rows)
