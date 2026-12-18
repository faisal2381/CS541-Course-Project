"""Check a local Ollama setup before a long run.

    python scripts/check_ollama.py                       # uses configs/ollama.yaml
    python scripts/check_ollama.py --config my.yaml --limit 10

For every model in the config it checks that:
  1. Ollama is running and the model is downloaded (prints the `ollama pull` command if not),
  2. a full-length transcript fits in the context window: a code word is hidden at the very
     START of a long prompt, and the model must repeat it (Ollama drops the start when a
     prompt is too long, so a cut prompt fails this test),
  3. how fast it runs, and from that, roughly how long the whole run will take.
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wtsl.llm import LLM, ModelSpec  # noqa: E402
from wtsl.utils import load_config, read_jsonl  # noqa: E402

CODE = "PELICAN-47"

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(ROOT / "configs/ollama.yaml"))
ap.add_argument("--limit", type=int, default=10, help="transcripts you plan to run (for the time estimate)")
args = ap.parse_args()

cfg = load_config(args.config)
m = cfg["models"]
roles = [("drafter", m["drafter"])] + [("summarizer", s) for s in m["summarizers"]] + [("judge", m["judge"])]
specs = [(role, ModelSpec.from_dict(d)) for role, d in roles]
specs = [(r, s) for r, s in specs if s.backend == "ollama"]
if not specs:
    sys.exit("No models with backend: ollama in this config.")

# 1. server + downloaded models
base = (specs[0][1].base_url or "http://localhost:11434").rstrip("/").removesuffix("/v1")
try:
    with urllib.request.urlopen(f"{base}/api/tags", timeout=10) as r:
        have = {x["name"] for x in json.loads(r.read())["models"]}
except Exception:
    sys.exit(f"Cannot reach Ollama at {base}. Open the Ollama app (or run `ollama serve`) and retry.")
have |= {n.removesuffix(":latest") for n in have}
missing = sorted({s.model for _, s in specs if s.model not in have})
print(f"Ollama is running at {base}.")
if missing:
    print("\nThese models are not downloaded yet. Run:\n")
    for name in missing:
        print(f"  ollama pull {name}")
    sys.exit("\nThen run this check again.")
print("All models are downloaded.\n")

# 2. a realistic long prompt: a real transcript if one is prepared, else filler text
max_words = int(cfg["data"].get("max_input_words") or 6000)
docs = read_jsonl(Path(cfg["paths"]["data_dir"]) / "transcripts.jsonl")
if docs:
    body = " ".join((docs[0]["prepared"] + " " + docs[0]["qa"]).split()[:max_words])
    source = f"transcript {docs[0]['doc_id']}"
else:
    filler = ("Revenue for the quarter grew modestly while operating margins were stable and the "
              "company reiterated its outlook for the full year. ")
    body = " ".join((filler * (max_words // 20 + 1)).split()[:max_words])
    source = "filler text"
words = len(body.split())

print(f"Long-context test: a code word, then {words} words of {source}, then a question.\n")
rows = []
for role, spec in specs:
    long_ctx = role != "judge"   # the judge never sees a transcript
    prompt = (f"Remember this code word: {CODE}.\n\n{body if long_ctx else body[:6000]}\n\n"
              "What was the code word at the very beginning? Reply with only the code word.")
    llm = LLM(spec, ROOT / "outputs_check_cache")
    print(f"  {role:<10} {spec.model:<16} ...", end="", flush=True)
    try:
        out = llm._ollama(prompt, "", "")
    except Exception as e:
        print(f" FAILED: {e}")
        rows.append((role, spec, None))
        continue
    st = llm.last_stats
    ok = CODE.lower() in out.lower()
    pps = st["prompt_tokens"] / st["prompt_seconds"] if st.get("prompt_seconds") else 0
    gps = st["output_tokens"] / st["output_seconds"] if st.get("output_seconds") else 0
    print(f" {'OK  ' if ok else 'CUT?'} {st['prompt_tokens']:>6} prompt tokens, "
          f"{pps:6.0f} tok/s reading, {gps:5.1f} tok/s writing, {st['seconds']:5.0f}s")
    if not ok:
        print(f"      The model did not repeat the code word (it said {out.strip()[:60]!r}).\n"
              f"      The start of the prompt may have been cut: raise num_ctx for this model.")
    rows.append((role, spec, (st["prompt_tokens"], pps, gps)))

# 3. time estimate (rough): per transcript, the drafter reads it once; each summarizer reads it
#    about 5 times (baseline, M1, M2 x2, M3 as two halves); the judge makes 4 calls per summarizer.
n = args.limit
n_sum = len(m["summarizers"])
total = 0.0
for role, spec, r in rows:
    if not r:
        continue
    toks, pps, gps = r
    pps, gps = pps or 100, gps or 10
    if role == "drafter":
        sec = n * (toks / pps + 1500 / gps)
    elif role == "summarizer":
        sec = n * (5 * toks / pps + 6 * 250 / gps)
    else:
        sec = n * 4 * n_sum * (2000 / pps + 500 / gps)
    total += sec
print(f"\nRough time for --limit {n}: about {total / 3600:.1f} hours "
      f"(plus a few seconds each time Ollama switches models).")
print("Keep the Mac plugged in and awake: put `caffeinate -i` in front of each command.")
