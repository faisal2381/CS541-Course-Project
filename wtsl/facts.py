"""Step 1 (Label): an LLM drafts the fact list for each transcript, which you then
review and correct by hand in a CSV. The reviewed CSV is the ground truth."""
from __future__ import annotations

import re

import pandas as pd
from tqdm import tqdm

from . import NEG_CATEGORIES, POS_CATEGORIES
from .data import format_transcript
from .llm import LLM
from .prompts import DRAFT_FACTS, DRAFT_FACTS_SYSTEM
from .utils import extract_json, write_jsonl

REVIEW_COLUMNS = ["fact_id", "doc_id", "keep", "polarity", "category", "section",
                  "fact", "evidence", "evidence_found", "notes"]


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _locate(evidence: str, doc: dict) -> str | None:
    """Return 'prepared' / 'qa' if the evidence quote is found in that section."""
    ev = _norm(evidence)
    if len(ev) < 12:
        return None
    probe = " ".join(ev.split()[:10])  # first 10 words is robust to small quote edits
    if probe in _norm(doc["prepared"]):
        return "prepared"
    if doc["qa"] and probe in _norm(doc["qa"]):
        return "qa"
    return None


def _clean_fact(raw: dict) -> dict | None:
    pol = str(raw.get("polarity", "")).lower().strip()
    cat = str(raw.get("category", "")).lower().strip()
    if pol not in ("negative", "positive"):
        pol = "negative" if cat in NEG_CATEGORIES else "positive" if cat in POS_CATEGORIES else ""
    if not pol or not str(raw.get("fact", "")).strip():
        return None
    valid = NEG_CATEGORIES if pol == "negative" else POS_CATEGORIES
    if cat not in valid:
        cat = "other_negative" if pol == "negative" else "other_positive"
    sec = str(raw.get("section", "prepared")).lower()
    sec = "qa" if sec in ("qa", "q&a", "questions") else "prepared"
    return {"polarity": pol, "category": cat, "section": sec,
            "fact": str(raw["fact"]).strip(), "evidence": str(raw.get("evidence", "")).strip()}


def draft_facts(cfg: dict, docs: list[dict], drafter: LLM, out_jsonl: str, review_csv: str) -> pd.DataFrame:
    fcfg = cfg.get("facts", {})
    max_in = cfg["data"].get("max_input_words")
    rows = []
    for doc in tqdm(docs, desc=f"Drafting facts ({drafter.spec.name})"):
        prompt = DRAFT_FACTS.format(transcript=format_transcript(doc, "full", max_in),
                                    min_facts=fcfg.get("min_facts", 12),
                                    max_facts=fcfg.get("max_facts", 25))
        try:
            parsed = extract_json(drafter.complete(prompt, DRAFT_FACTS_SYSTEM, task="draft_facts"))
            raw_facts = parsed.get("facts", parsed) if isinstance(parsed, dict) else parsed
        except ValueError as e:
            print(f"  ! {doc['doc_id']}: could not parse drafter output ({e}); skipping")
            continue
        n = 0
        for raw in raw_facts:
            fact = _clean_fact(raw) if isinstance(raw, dict) else None
            if not fact:
                continue
            n += 1
            found = _locate(fact["evidence"], doc)
            if found:  # trust where the quote actually is over the model's guess
                fact["section"] = found
            rows.append({"fact_id": f"{doc['doc_id']}__F{n:02d}", "doc_id": doc["doc_id"],
                         "keep": "Y", **fact, "evidence_found": "Y" if found else "N", "notes": ""})
    write_jsonl(out_jsonl, rows)
    df = pd.DataFrame(rows, columns=REVIEW_COLUMNS)
    df.to_csv(review_csv, index=False)
    neg = (df["polarity"] == "negative").sum() if len(df) else 0
    print(f"Drafted {len(df)} facts ({neg} negative) for {df['doc_id'].nunique() if len(df) else 0} "
          f"transcripts -> {review_csv}")
    print("Next: review that CSV (see LABELING_GUIDE.md), save it as the gold file named in config.")
    return df


def load_gold(path: str) -> pd.DataFrame:
    """Read the human-reviewed facts CSV. Rows with keep = N are dropped; rows you
    added by hand without a fact_id get one."""
    df = pd.read_csv(path, dtype=str).fillna("")
    df = df[~df["keep"].str.strip().str.upper().isin(["N", "NO", "0", "FALSE"])].copy()
    df["polarity"] = df["polarity"].str.strip().str.lower()
    df["category"] = df["category"].str.strip().str.lower()
    df["section"] = df["section"].str.strip().str.lower().replace({"q&a": "qa"})
    bad = df[~df["polarity"].isin(["negative", "positive"]) |
             ~df["category"].isin(NEG_CATEGORIES + POS_CATEGORIES) |
             ~df["section"].isin(["prepared", "qa"])]
    if len(bad):
        print(f"WARNING: {len(bad)} rows have an invalid polarity/category/section and are ignored:")
        print(bad[["fact_id", "doc_id", "polarity", "category", "section"]].head(10).to_string(index=False))
        df = df.drop(bad.index)
    missing = df["fact_id"].str.strip() == ""
    for i, idx in enumerate(df[missing].index, 1):
        df.at[idx, "fact_id"] = f"{df.at[idx, 'doc_id']}__H{i:03d}"
    dup = df["fact_id"].duplicated()
    if dup.any():
        raise ValueError(f"Duplicate fact_id values in {path}: {df.loc[dup, 'fact_id'].tolist()[:5]}")
    return df.reset_index(drop=True)
