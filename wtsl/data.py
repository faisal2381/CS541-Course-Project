"""Load earnings call transcripts and split them into prepared remarks and Q&A.

Sources (``data.source`` in config.yaml)
- ``ectsum``  : ECTSum ``ects/*.txt`` files. Note: ECTSum transcripts are almost all
                prepared remarks only (the analyst Q&A was removed), so they cannot
                test H2 or fix M3. Fine for H1 and fixes M1/M2.
- ``hf``      : a Hugging Face dataset with full transcripts (default
                ``kurry/sp500_earnings_transcripts``). Needed for H2 / M3.
- ``textdir`` : a folder of plain .txt transcripts (one call per file).
- ``jsonl``   : a local JSONL file with {"doc_id", "text"} per line.
"""
from __future__ import annotations

import random
import re
from pathlib import Path

from .utils import split_sentences, word_count, write_jsonl, read_jsonl

# Phrases that mark the start of the analyst Q&A. We take the earliest match that
# sits after MIN_QA_POSITION of the transcript, so intro lines like "after our
# remarks we'll open the call for questions" do not trigger a split.
QA_PATTERNS = [
    r"question[- ]and[- ]answer (session|portion|period)",
    r"\bwe(?:'ll| will) now (?:begin|open|take|start|conduct)[^.?!]{0,60}question",
    r"\b(?:our|the) (?:first|1st) question (?:comes|is coming|is) from",
    r"\[operator instructions\]",
    r"\bopen (?:up )?the (?:call|line|lines|floor) (?:up )?(?:for|to) (?:your |any )?questions",
    r"\b(?:turn|hand) (?:it|the call|things) (?:back )?over to the operator[^.?!]{0,40}(?:q&a|questions)",
    r"\bwe(?:'d| would) (?:now )?be (?:happy|glad|pleased) to take (?:your |any )?questions",
    r"\bcan we (?:have|take) (?:the|our) first question",
    r"\bwho do we have (?:on|for) (?:the|our) first question",
]
MIN_QA_POSITION = 0.2


def split_prepared_qa(text: str) -> tuple[str, str]:
    """Return (prepared_remarks, qa). qa is '' when no Q&A marker is found."""
    low = text.lower()
    n = len(text)
    best = None
    for pat in QA_PATTERNS:
        for m in re.finditer(pat, low):
            if m.start() >= MIN_QA_POSITION * n:
                if best is None or m.start() < best:
                    best = m.start()
                break
    if best is None:
        return text.strip(), ""
    # move the cut back to the start of the sentence/line containing the marker
    cut = max(text.rfind("\n", 0, best), text.rfind(". ", 0, best), text.rfind("? ", 0, best))
    cut = cut + 1 if cut != -1 else best
    return text[:cut].strip(), text[cut:].strip()


def _make_doc(doc_id: str, text: str, source: str, **meta) -> dict:
    prepared, qa = split_prepared_qa(text)
    return {
        "doc_id": doc_id,
        "source": source,
        **meta,
        "prepared": prepared,
        "qa": qa,
        "has_qa": bool(qa),
        "n_words": word_count(text),
        "n_words_qa": word_count(qa),
    }


# ------------------------------------------------------------------ loaders
def _load_textdir(folder: str, source: str) -> list[dict]:
    files = sorted(Path(folder).glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No .txt files in {folder}")
    return [_make_doc(f.stem, f.read_text(encoding="utf-8", errors="ignore"), source)
            for f in files]


def _load_jsonl(path: str) -> list[dict]:
    rows = read_jsonl(path)
    return [_make_doc(str(r.get("doc_id", i)), r["text"], "jsonl",
                      **{k: v for k, v in r.items() if k not in ("doc_id", "text")})
            for i, r in enumerate(rows)]


TEXT_FIELD_CANDIDATES = ["transcript", "content", "text", "full_text", "body",
                         "transcript_text", "structured_content"]


def _record_text(rec: dict, field: str) -> str:
    if field != "auto":
        val = rec[field]
    else:
        val = None
        for f in TEXT_FIELD_CANDIDATES:
            if f in rec and rec[f]:
                val = rec[f]
                break
        if val is None:  # fall back to the longest string field
            strings = [v for v in rec.values() if isinstance(v, str)]
            val = max(strings, key=len) if strings else ""
    if isinstance(val, list):  # e.g. [{"speaker": ..., "text": ...}, ...]
        parts = []
        for turn in val:
            if isinstance(turn, dict):
                spk = turn.get("speaker") or turn.get("name") or ""
                txt = turn.get("text") or turn.get("content") or ""
                parts.append(f"{spk}: {txt}" if spk else txt)
            else:
                parts.append(str(turn))
        val = "\n".join(parts)
    return str(val)


def _record_id(rec: dict, i: int) -> str:
    ticker = rec.get("symbol") or rec.get("ticker") or rec.get("company_ticker")
    year = rec.get("year") or rec.get("fiscal_year") or rec.get("earnings_year")
    q = rec.get("quarter") or rec.get("fiscal_quarter")
    if ticker and year and q:
        return f"{ticker}_{year}_q{q}".replace("/", "-")
    return f"hf_{i}"


def _load_hf(cfg: dict) -> list[dict]:
    from datasets import load_dataset
    name = cfg.get("hf_dataset", "kurry/sp500_earnings_transcripts")
    split = cfg.get("hf_split", "train")
    field = cfg.get("hf_text_field", "auto")
    scan_limit = int(cfg.get("hf_scan_limit", 4000))
    years = cfg.get("years")  # e.g. [2022, 2024]
    print(f"Streaming {name} [{split}] (scanning up to {scan_limit} records)...")
    ds = load_dataset(name, split=split, streaming=True)
    ds = ds.shuffle(seed=int(cfg.get("seed", 13)), buffer_size=2000)
    docs = []
    for i, rec in enumerate(ds):
        if i >= scan_limit:
            break
        yr = rec.get("year") or rec.get("fiscal_year")
        if years and yr and not (years[0] <= int(yr) <= years[1]):
            continue
        text = _record_text(rec, field)
        if not text.strip():
            continue
        meta = {k: rec[k] for k in ("symbol", "ticker", "company_name", "year", "quarter", "date")
                if k in rec and isinstance(rec[k], (str, int, float))}
        docs.append(_make_doc(_record_id(rec, i), text, "hf", **meta))
    return docs


def load_documents(cfg: dict) -> list[dict]:
    src = cfg.get("source", "ectsum")
    if src == "ectsum":
        return _load_textdir(cfg["ectsum_dir"], "ectsum")
    if src == "textdir":
        return _load_textdir(cfg["textdir"], "textdir")
    if src == "jsonl":
        return _load_jsonl(cfg["jsonl_path"])
    if src == "hf":
        return _load_hf(cfg)
    raise ValueError(f"Unknown data.source {src!r}")


def prepare(cfg: dict, out_path: str) -> list[dict]:
    """Load, filter and sample documents; write them to out_path (JSONL)."""
    dcfg = cfg["data"]
    docs = load_documents(dcfg)
    n_total = len(docs)
    docs = [d for d in docs if d["n_words"] >= int(dcfg.get("min_words", 0))]
    if dcfg.get("require_qa"):
        docs = [d for d in docs if d["has_qa"] and d["n_words_qa"] >= int(dcfg.get("min_qa_words", 300))]
    # keep duplicates (same id) out
    seen, unique = set(), []
    for d in docs:
        if d["doc_id"] not in seen:
            seen.add(d["doc_id"]); unique.append(d)
    rng = random.Random(int(dcfg.get("seed", 13)))
    rng.shuffle(unique)
    sample = sorted(unique[: int(dcfg.get("n_docs", 60))], key=lambda d: d["doc_id"])
    write_jsonl(out_path, sample)
    n_qa = sum(d["has_qa"] for d in sample)
    print(f"Loaded {n_total} transcripts; {len(unique)} passed filters; kept {len(sample)} "
          f"({n_qa} with a Q&A section) -> {out_path}")
    if n_qa == 0:
        print("  NOTE: no Q&A sections found. H2 and fix M3 will be skipped. "
              "Use data.source: hf for full transcripts.")
    return sample


# ------------------------------------------------------------ formatting
def format_transcript(doc: dict, part: str = "full", max_words: int | None = None) -> str:
    """Render a document for a prompt, with [PREPARED REMARKS] / [Q&A] markers.
    part: 'full' | 'prepared' | 'qa'. If max_words is set, each section is
    shortened in proportion to its length."""
    prepared, qa = doc["prepared"], doc["qa"]
    if part == "prepared":
        qa = ""
    elif part == "qa":
        prepared = ""
    if max_words:
        total = word_count(prepared) + word_count(qa)
        if total > max_words:
            def cut(t: str) -> str:
                share = int(max_words * word_count(t) / total)
                return " ".join(t.split()[:share]) + " [...]"
            prepared = cut(prepared) if prepared else ""
            qa = cut(qa) if qa else ""
    blocks = []
    if prepared:
        blocks.append("[PREPARED REMARKS]\n" + prepared)
    if qa:
        blocks.append("[Q&A]\n" + qa)
    return "\n\n".join(blocks)


def section_sentences(doc: dict) -> list[tuple[str, str]]:
    return [(s, "prepared") for s in split_sentences(doc["prepared"])] + \
           [(s, "qa") for s in split_sentences(doc["qa"])]
