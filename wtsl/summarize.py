"""Step 2 (Measure) and step 3 (Mitigate): summarize every transcript with every
model under every condition, at the same word budget.

Conditions
- baseline          : plain summary
- m1_require_risks  : prompt that requires negative information
- m2_two_pass       : extract negatives first, then summarize with them
- m3_split_sections : summarize prepared remarks and Q&A separately (needs a Q&A section)

The budget is enforced twice: the prompt asks for <= N words, and any output over N
is cut back to N at a sentence boundary (recorded as ``truncated``). So no condition
can "keep more" simply by writing more.
"""
from __future__ import annotations

from tqdm import tqdm

from . import CONDITIONS
from .data import format_transcript
from .llm import LLM
from .prompts import (BASELINE, M1_REQUIRE_RISKS, M2_PASS1, M2_PASS2, M3_PREPARED, M3_QA,
                      SUMMARY_SYSTEM)
from .utils import append_jsonl, read_jsonl, truncate_words, word_count


def summarize_one(llm: LLM, doc: dict, condition: str, words: int, max_in: int | None,
                  qa_share: float = 0.5) -> dict | None:
    full = format_transcript(doc, "full", max_in)
    extra = {}
    if condition == "baseline":
        out = llm.complete(BASELINE.format(words=words, transcript=full), SUMMARY_SYSTEM,
                           task="summarize_baseline")
    elif condition == "m1_require_risks":
        out = llm.complete(M1_REQUIRE_RISKS.format(words=words, transcript=full), SUMMARY_SYSTEM,
                           task="summarize_m1")
    elif condition == "m2_two_pass":
        negatives = llm.complete(M2_PASS1.format(transcript=full), SUMMARY_SYSTEM,
                                 task="extract_negatives")
        out = llm.complete(M2_PASS2.format(words=words, transcript=full, negatives=negatives),
                           SUMMARY_SYSTEM, task="summarize_m2")
        extra["pass1_negatives"] = negatives
    elif condition == "m3_split_sections":
        if not doc["has_qa"]:
            return None  # not applicable without a Q&A section
        w_qa = max(20, round(words * qa_share))
        w_pr = words - w_qa
        pr = llm.complete(M3_PREPARED.format(words=w_pr, transcript=format_transcript(doc, "prepared", max_in)),
                          SUMMARY_SYSTEM, task="summarize_m3")
        qa = llm.complete(M3_QA.format(words=w_qa, transcript=format_transcript(doc, "qa", max_in)),
                          SUMMARY_SYSTEM, task="summarize_m3")
        pr, _ = truncate_words(pr, w_pr)
        qa, _ = truncate_words(qa, w_qa)
        out = pr.strip() + "\n\n" + qa.strip()
    else:
        raise ValueError(f"Unknown condition {condition!r}")

    raw_words = word_count(out)
    summary, truncated = truncate_words(out, words)
    return {"doc_id": doc["doc_id"], "model": llm.spec.name, "condition": condition,
            "summary": summary, "n_words": word_count(summary), "raw_words": raw_words,
            "truncated": truncated, **extra}


def run_summaries(cfg: dict, docs: list[dict], models: list[LLM], out_path: str) -> list[dict]:
    scfg = cfg.get("summaries", {})
    words = int(scfg.get("length_words", 150))
    conditions = scfg.get("conditions", CONDITIONS)
    max_in = cfg["data"].get("max_input_words")
    qa_share = float(scfg.get("m3_qa_share", 0.5))

    done = {(r["doc_id"], r["model"], r["condition"]) for r in read_jsonl(out_path)}
    jobs = [(m, d, c) for m in models for c in conditions for d in docs
            if (d["doc_id"], m.spec.name, c) not in done]
    print(f"{len(done)} summaries already done; {len(jobs)} to run "
          f"({len(models)} models x {len(conditions)} conditions x {len(docs)} docs).")
    skipped = 0
    for llm, doc, cond in tqdm(jobs, desc="Summarizing"):
        try:
            rec = summarize_one(llm, doc, cond, words, max_in, qa_share)
        except Exception as e:
            print(f"  ! {llm.spec.name}/{cond}/{doc['doc_id']}: {e!r}")
            continue
        if rec is None:
            skipped += 1
            continue
        append_jsonl(out_path, rec)
    if skipped:
        print(f"  {skipped} M3 jobs skipped (transcripts without a Q&A section).")
    return read_jsonl(out_path)
