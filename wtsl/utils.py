"""Small shared helpers: config, JSONL I/O, text utilities, JSON extraction."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

import yaml


def load_config(path: str | os.PathLike) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("paths", {})
    p = cfg["paths"]
    p.setdefault("data_dir", "data")
    p.setdefault("out_dir", "outputs")
    p.setdefault("cache_dir", "outputs/cache")
    for key in ("data_dir", "out_dir", "cache_dir"):
        Path(p[key]).mkdir(parents=True, exist_ok=True)
    return cfg


def write_jsonl(path: str | os.PathLike, rows: Iterable[dict]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def append_jsonl(path: str | os.PathLike, row: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def split_sentences(text: str) -> list[str]:
    """Light sentence splitter (no extra dependency). Good enough for transcripts."""
    out: list[str] = []
    for para in re.split(r"\n+", text):
        para = para.strip()
        if not para:
            continue
        out.extend(s.strip() for s in _SENT_SPLIT.split(para) if s.strip())
    return out


def word_count(text: str) -> int:
    return len(text.split())


def truncate_words(text: str, max_words: int) -> tuple[str, bool]:
    """Cut text to at most max_words, preferring a sentence boundary.
    Returns (text, was_truncated)."""
    words = text.split()
    if len(words) <= max_words:
        return text.strip(), False
    kept: list[str] = []
    count = 0
    for sent in split_sentences(text):
        n = len(sent.split())
        if count + n > max_words:
            break
        kept.append(sent)
        count += n
    if not kept:  # first sentence alone is too long: hard cut
        return " ".join(words[:max_words]), True
    return " ".join(kept), True


def extract_json(text: str) -> Any:
    """Pull the first JSON object or array out of an LLM reply (handles code fences
    and leading chatter). Raises ValueError if nothing parses."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"No JSON found in model output: {text[:200]!r}")
