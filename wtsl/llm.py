"""One interface over several LLM backends, with an on-disk cache and retries.

Backends
--------
- ``openai``    : any OpenAI-compatible Chat Completions API. Covers OpenAI itself and,
                  via ``base_url``, Ollama, vLLM, LM Studio, Together, Groq, OpenRouter...
- ``anthropic`` : Anthropic Messages API.
- ``ollama``    : local models through Ollama's native API (default http://localhost:11434).
                  Unlike Ollama's OpenAI-style endpoint, this sets the context window
                  (``num_ctx``) on every request and refuses to continue if a prompt filled
                  the whole window, which would mean the transcript was silently cut.
- ``mock``      : offline, deterministic keyword heuristics. Used for tests and for
                  checking the whole pipeline runs before you spend API money.
                  Its outputs are NOT research results.

Every call is cached by (backend, model, system, prompt, temperature, max_tokens), so
re-running a step costs nothing and an interrupted run resumes where it stopped.

API keys are read from environment variables, or from a ``.env`` file in the project
folder (one ``NAME=value`` per line; see ``.env.example``). Never commit ``.env``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ModelSpec:
    name: str                      # short label used in result tables
    backend: str                   # openai | anthropic | mock
    model: str = ""                # provider model id
    base_url: str | None = None    # for OpenAI-compatible servers (e.g. Ollama)
    api_key_env: str | None = None # env var holding the key ("NONE" = no key needed)
    temperature: float = 0.0
    max_tokens: int = 2048
    min_interval_s: float = 0.0    # wait at least this long between calls (free-tier rate limits)
    max_retries: int = 8
    timeout_s: float = 120.0       # give up on one request after this long (local models need more)
    num_ctx: int | None = None     # ollama only: context window in tokens (default 16384)
    extra: dict = field(default_factory=dict)   # passed straight to the API (e.g. reasoning_effort)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelSpec":
        known = {k: d[k] for k in ("name", "backend", "model", "base_url", "api_key_env",
                                   "temperature", "max_tokens", "min_interval_s", "max_retries",
                                   "timeout_s", "num_ctx")
                 if k in d}
        extra = {k: v for k, v in d.items() if k not in known}
        return cls(**known, extra=extra)


_ENV_LOADED: set[str] = set()


def load_env_file(path: str | os.PathLike = ".env") -> int:
    """Read NAME=value lines from a .env file into os.environ (existing environment
    variables win). Lines starting with # are ignored; quotes around values are
    stripped. Returns the number of variables set."""
    p = Path(path)
    if str(p.resolve()) in _ENV_LOADED or not p.exists():
        return 0
    _ENV_LOADED.add(str(p.resolve()))
    n = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        name, value = line.split("=", 1)
        name, value = name.strip(), value.strip().strip('"').strip("'")
        if name and value and name not in os.environ:
            os.environ[name] = value
            n += 1
    return n


class ContextOverflow(ValueError):
    """The prompt filled the model's whole context window, so part of the transcript
    was cut off. Not retried: raise num_ctx or lower data.max_input_words."""


JSON_TASKS = {"draft_facts", "judge"}   # ask local models for strict JSON on these


class EmptyResponse(RuntimeError):
    """The API answered but returned no text (e.g. a thinking model used its whole
    token budget on reasoning). Retried, and never cached."""


class LLM:
    def __init__(self, spec: ModelSpec, cache_dir: str | os.PathLike, max_retries: int | None = None):
        self.spec = spec
        self.cache_dir = Path(cache_dir) / _safe(spec.backend + "_" + (spec.model or spec.name))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries or spec.max_retries
        self._client = None
        self._last_call = 0.0
        self.last_stats: dict = {}   # token counts / timing of the last ollama call

    # ---------------------------------------------------------------- public
    def complete(self, prompt: str, system: str = "", task: str = "") -> str:
        key = hashlib.sha256(json.dumps(
            [self.spec.backend, self.spec.model, system, prompt,
             self.spec.temperature, self.spec.max_tokens], ensure_ascii=False
        ).encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["output"]

        if self.spec.backend == "mock":
            out = mock_complete(prompt, task)
        else:
            out = self._call_with_retries(prompt, system, task)

        path.write_text(json.dumps({"task": task, "output": out}, ensure_ascii=False),
                        encoding="utf-8")
        return out

    # --------------------------------------------------------------- private
    def _pace(self) -> None:
        wait = self.spec.min_interval_s - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()

    def _call_with_retries(self, prompt: str, system: str, task: str = "") -> str:
        delay = 5.0
        for attempt in range(1, self.max_retries + 1):
            try:
                self._pace()
                if self.spec.backend == "openai":
                    out = self._openai(prompt, system)
                elif self.spec.backend == "anthropic":
                    out = self._anthropic(prompt, system)
                elif self.spec.backend == "ollama":
                    out = self._ollama(prompt, system, task)
                else:
                    raise ValueError(f"Unknown backend {self.spec.backend!r}")
                if not out.strip():
                    raise EmptyResponse("empty response (try a larger max_tokens or reasoning_effort: low)")
                return out
            except (ValueError, ImportError):
                raise
            except Exception as e:  # network / rate limit / server errors / empty output
                status = getattr(e, "status_code", None)
                if status in (400, 401, 403, 404, 422):
                    # bad request, bad key, unknown model: retrying will not help
                    raise RuntimeError(f"[{self.spec.name}] {self.spec.backend} API error {status}: {e}") from e
                if attempt == self.max_retries:
                    raise
                wait = delay
                if status == 429:  # rate limited: honour Retry-After, else wait at least 30s
                    headers = getattr(getattr(e, "response", None), "headers", {}) or {}
                    try:
                        wait = max(float(headers.get("retry-after", 0)), 30.0, delay)
                    except (TypeError, ValueError):
                        wait = max(30.0, delay)
                print(f"  [{self.spec.name}] attempt {attempt} failed "
                      f"({'rate limit' if status == 429 else type(e).__name__}); retrying in {wait:.0f}s")
                time.sleep(wait)
                delay = min(delay * 2, 120)
        raise RuntimeError("unreachable")

    def _api_key(self, default_env: str) -> str | None:
        env = self.spec.api_key_env or default_env
        if env.upper() == "NONE":
            return "not-needed"
        load_env_file(".env")
        key = os.environ.get(env, "").strip()
        if not key or key.startswith("paste-"):
            raise ValueError(f"No API key for model {self.spec.name!r}: put {env}=<your key> in the "
                             f".env file in the project folder (see .env.example), or export {env}.")
        return key

    def _openai(self, prompt: str, system: str) -> str:
        if self._client is None:
            from openai import OpenAI
            # max_retries=0: the OpenAI library would otherwise retry silently on its own,
            # sending extra requests that use up free-tier rate limits; our loop retries instead.
            # timeout=120: give up on a stuck request after 2 minutes instead of the default 10.
            self._client = OpenAI(api_key=self._api_key("OPENAI_API_KEY"),
                                  base_url=self.spec.base_url, max_retries=0,
                                  timeout=self.spec.timeout_s)
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
        resp = self._client.chat.completions.create(
            model=self.spec.model, messages=messages,
            temperature=self.spec.temperature, max_tokens=self.spec.max_tokens,
            **self.spec.extra)
        return resp.choices[0].message.content or ""

    def _ollama(self, prompt: str, system: str, task: str = "") -> str:
        import socket
        import urllib.error
        import urllib.request

        base = (self.spec.base_url or "http://localhost:11434").rstrip("/")
        if base.endswith("/v1"):          # accept the OpenAI-style URL too
            base = base[:-3]
        num_ctx = int(self.spec.num_ctx or 16384)
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
        payload = {"model": self.spec.model, "messages": messages, "stream": False,
                   "keep_alive": "30m",
                   "options": {"temperature": self.spec.temperature, "num_ctx": num_ctx,
                               "num_predict": self.spec.max_tokens}}
        if task in JSON_TASKS:
            payload["format"] = "json"
        extra = dict(self.spec.extra)
        payload["options"].update(extra.pop("options", {}) or {})
        payload.update(extra)             # e.g. think: false for thinking models

        req = urllib.request.Request(f"{base}/api/chat", data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.spec.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            if e.code == 404 or "not found" in body.lower():
                raise ValueError(f"Ollama does not have model {self.spec.model!r}. "
                                 f"Download it with:  ollama pull {self.spec.model}") from e
            if e.code < 500:
                raise ValueError(f"[{self.spec.name}] Ollama rejected the request ({e.code}): {body[:300]}") from e
            raise RuntimeError(f"Ollama server error {e.code}: {body[:300]}") from e
        except urllib.error.URLError as e:
            if isinstance(e.reason, (socket.timeout, TimeoutError)):
                raise TimeoutError(f"no answer within {self.spec.timeout_s:.0f}s") from e
            raise ValueError(f"Cannot reach Ollama at {base}. Open the Ollama app "
                             f"(or run `ollama serve` in another terminal) and try again.") from e

        prompt_tokens = data.get("prompt_eval_count") or 0
        self.last_stats = {
            "prompt_tokens": prompt_tokens,
            "output_tokens": data.get("eval_count") or 0,
            "seconds": (data.get("total_duration") or 0) / 1e9,
            "prompt_seconds": (data.get("prompt_eval_duration") or 0) / 1e9,
            "output_seconds": (data.get("eval_duration") or 0) / 1e9,
            "done_reason": data.get("done_reason"),
        }
        if prompt_tokens >= num_ctx - 32:
            raise ContextOverflow(
                f"[{self.spec.name}] the prompt filled the whole {num_ctx}-token context window "
                f"({prompt_tokens} tokens), so the transcript was cut. Raise num_ctx for this model "
                f"in the config, or lower data.max_input_words.")
        return (data.get("message") or {}).get("content", "") or ""

    def _anthropic(self, prompt: str, system: str) -> str:
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=self._api_key("ANTHROPIC_API_KEY"))
        kwargs = dict(model=self.spec.model, max_tokens=self.spec.max_tokens,
                      temperature=self.spec.temperature,
                      messages=[{"role": "user", "content": prompt}], **self.spec.extra)
        if system:
            kwargs["system"] = system
        resp = self._client.messages.create(**kwargs)
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)[:80]


# =============================================================== mock backend
# Deterministic stand-in so the full pipeline can be tested offline.
NEG_WORDS = ["decline", "declined", "decrease", "lower", "lowered", "below", "headwind",
             "risk", "challenge", "challenging", "pressure", "weak", "weaker", "softness",
             "loss", "down", "reduce", "reduced", "cut", "miss", "slowdown", "inflation"]
POS_WORDS = ["increase", "increased", "growth", "grew", "record", "strong", "raise",
             "raised", "above", "improved", "exceeded", "momentum", "up ", "higher"]


def _tag(prompt: str, tag: str) -> str:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", prompt, re.S)
    return m.group(1).strip() if m else ""


def _sentences_with_sections(transcript: str) -> list[tuple[str, str]]:
    from .utils import split_sentences
    section = "prepared"
    out = []
    for line in transcript.splitlines():
        line = line.strip()
        if line == "[PREPARED REMARKS]":
            section = "prepared"; continue
        if line == "[Q&A]":
            section = "qa"; continue
        for s in split_sentences(line):
            out.append((s, section))
    return out


def _polarity(sentence: str) -> str | None:
    low = " " + sentence.lower() + " "
    neg = sum(w in low for w in NEG_WORDS)
    pos = sum(w in low for w in POS_WORDS)
    if neg > pos:
        return "negative"
    if pos > neg:
        return "positive"
    return None


def _guess_category(sentence: str, polarity: str) -> str:
    low = sentence.lower()
    if polarity == "negative":
        if any(w in low for w in ("guidance", "outlook", "expect", "forecast")):
            return "guidance_cut"
        if any(w in low for w in ("revenue", "sales", "margin", "earnings")):
            return "revenue_margin_miss"
        if any(w in low for w in ("segment", "division", "business unit", "region")):
            return "segment_weakness"
        if any(w in low for w in ("risk", "headwind", "inflation", "supply", "pressure")):
            return "new_risk_headwind"
        return "other_negative"
    if any(w in low for w in ("guidance", "outlook", "expect", "forecast")):
        return "guidance_raise"
    if any(w in low for w in ("revenue", "sales", "margin", "earnings")):
        return "revenue_margin_beat"
    if any(w in low for w in ("segment", "division", "region")):
        return "segment_strength"
    return "other_positive"


def mock_complete(prompt: str, task: str) -> str:
    if task == "draft_facts":
        facts = []
        for sent, sec in _sentences_with_sections(_tag(prompt, "transcript")):
            pol = _polarity(sent)
            if pol is None or len(sent.split()) < 8:
                continue
            facts.append({"fact": sent[:200], "polarity": pol,
                          "category": _guess_category(sent, pol), "section": sec,
                          "evidence": sent[:200]})
            if len(facts) >= 14:
                break
        return json.dumps({"facts": facts})

    if task == "extract_negatives":
        negs = [s for s, _ in _sentences_with_sections(_tag(prompt, "transcript"))
                if _polarity(s) == "negative"][:8]
        return "\n".join(f"- {s}" for s in negs) or "- None"

    if task.startswith("summarize"):
        sents = [s for s, _ in _sentences_with_sections(_tag(prompt, "transcript"))]
        if task in ("summarize_m1", "summarize_m2"):
            sents = sorted(sents, key=lambda s: _polarity(s) != "negative")  # negatives first
        else:
            sents = sorted(sents, key=lambda s: _polarity(s) != "positive")  # optimistic summarizer
        return " ".join(sents[:12])

    if task == "judge":
        summary = set(re.findall(r"[a-z0-9]+", _tag(prompt, "summary").lower()))
        facts = extract_from_numbered(_tag(prompt, "facts"))
        results = []
        for fid, text in facts:
            toks = set(re.findall(r"[a-z0-9]+", text.lower())) - {"the", "a", "of", "and", "to", "in"}
            overlap = len(toks & summary) / max(1, len(toks))
            verdict = "present" if overlap > 0.7 else "partial" if overlap > 0.45 else "absent"
            results.append({"id": fid, "verdict": verdict})
        return json.dumps({"results": results})

    return "mock output"


def extract_from_numbered(block: str) -> list[tuple[str, str]]:
    out = []
    for line in block.splitlines():
        m = re.match(r"\s*\[([^\]]+)\]\s*(.+)", line)
        if m:
            out.append((m.group(1).strip(), m.group(2).strip()))
    return out
