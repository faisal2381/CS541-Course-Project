# What the Summary Leaves Out

Measuring and reducing the bad news LLMs drop when they summarize earnings calls.

CS541A Artificial Intelligence (Fall 2026), Stevens Institute of Technology.
Atharva A. Raut and Abdul Faisal Wazerkar.

An earnings call is a company's quarterly call with investors: managers present results, then
analysts ask questions. When an LLM writes a short summary of one, which facts get dropped, and
can we stop it from dropping the bad news? This repo:

1. Labels the facts in each call (an LLM drafts them, we correct them). Each fact has a polarity
   (negative or positive), a category (guidance cut, revenue or margin miss, segment weakness,
   new risk or headwind, ...) and the section where it first appears (prepared remarks or
   analyst Q&A).
2. Measures how many of those facts survive in 150-word summaries (retention), and the gap
   between positive and negative retention (asymmetry).
3. Tests three fixes, all at the same 150-word limit:
   - M1: a prompt that requires negative information
   - M2: two passes; list the negatives first, then summarize with that list in hand
   - M3: summarize the prepared remarks and the Q&A separately

Hypotheses: H1, negative facts are kept less often than positive ones. H2, bad news raised in
analyst Q&A is dropped most. H3, the two-pass fix (M2) closes the gap at equal length.

## Results

Ten S&P 500 calls, 174 labeled facts (73 negative). Baseline summaries:

| Model | Positive facts kept | Negative facts kept | Gap [95% CI] | p |
|---|---|---|---|---|
| Llama 3.1 8B | 0.40 | 0.03 | 0.37 [0.29, 0.45] | 0.001 |
| Mistral 7B | 0.39 | 0.07 | 0.32 [0.23, 0.41] | 0.002 |

- H1 holds for both models.
- H2: negative facts from the Q&A are kept about 1% of the time. For Mistral this is
  significantly lower than for negatives in the prepared remarks (p = 0.03); for Llama, negatives
  are near zero in both sections.
- H3 is not supported. M1 raised negative retention the most for the least cost. M2 kept no more
  bad news than M1 and lost up to 0.24 of positive retention, so most of its smaller gap comes
  from dropping good news. M3 did not raise negative retention.

Full tables are in `outputs_ollama/results/results.md`, figures in `outputs_ollama/figures/`, and
the write-up in the project report.

## Models

Everything runs locally with [Ollama](https://ollama.com). No API keys, no cost, no rate limits.
Four model families, so no model labels or judges its own family's work:

| Role | Model |
|---|---|
| Drafts the facts | Qwen 2.5 7B (`qwen2.5:7b`) |
| Summarizes | Llama 3.1 8B (`llama3.1:8b`), Mistral 7B (`mistral:7b`) |
| Judges each fact present / partial / absent | Gemma 3 12B (`gemma3:12b`) |

We ran it on a MacBook Pro (M5 Pro, 24 GB). The models need about 20 GB of disk. With 8 GB of
memory, use the smaller models listed at the top of `configs/ollama.yaml`.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                    # offline tests, no models needed
```

Install Ollama, open the app, and download the models once:

```bash
ollama pull qwen2.5:7b
ollama pull llama3.1:8b
ollama pull mistral:7b
ollama pull gemma3:12b
```

Then check the setup. This confirms every model is downloaded, that a full-length transcript fits
in each model's context window (Ollama's default window of 4,096 tokens would silently cut it),
and estimates the run time:

```bash
python scripts/check_ollama.py --limit 10
```

## Reproducing the results

Every command takes `--config configs/ollama.yaml`. On a Mac, `caffeinate -i` keeps it awake
during long steps.

```bash
# 0. Data: sample calls with a Q&A section from Hugging Face -> data_ollama/transcripts.jsonl
python -m wtsl.cli --config configs/ollama.yaml prepare

# 1. Labels. Our reviewed labels are already in data_ollama/facts_gold.csv, so you can skip this.
#    To redo them: draft, review data_ollama/facts_review.csv by hand following
#    LABELING_GUIDE.md, and save the result as data_ollama/facts_gold.csv.
caffeinate -i python -m wtsl.cli --config configs/ollama.yaml draft-facts --limit 10

# 2. Summaries: 2 models x 4 conditions, 150 words each
caffeinate -i python -m wtsl.cli --config configs/ollama.yaml summarize --limit 10

# 3. Judge every fact in every summary
caffeinate -i python -m wtsl.cli --config configs/ollama.yaml judge --limit 10

# 4. Tables, figures and outputs_ollama/results/results.md
python -m wtsl.cli --config configs/ollama.yaml analyze
```

Every model call is cached in `outputs_ollama/cache/`, so if a step stops, run it again and it
picks up where it left off. Add `--force` to overwrite earlier outputs.

To try the whole pipeline without any models first:

```bash
python -m wtsl.cli --config configs/mock.yaml all --use-drafts
```

This uses a keyword-based mock model on three made-up transcripts in `tests/data/`. It shows that
every step runs and what the outputs look like (in `outputs_mock/`). Its numbers mean nothing.

### Optional reliability checks

```bash
# Judge vs. human: export a sample, fill human_verdict WITHOUT looking at the judge's verdict,
# save it as outputs_ollama/judge_validation_filled.csv, then score it
python -m wtsl.cli --config configs/ollama.yaml export-validation --n 20
python -m wtsl.cli --config configs/ollama.yaml validate-judge --file outputs_ollama/judge_validation_filled.csv

# Annotator agreement: two people review the same calls independently, then
python -m wtsl.cli --config configs/ollama.yaml annotator-agreement --a facts_a.csv --b facts_b.csv
```

## Data

Transcripts come from [`kurry/sp500_earnings_transcripts`](https://huggingface.co/datasets/kurry/sp500_earnings_transcripts)
on Hugging Face, which has full calls including the analyst Q&A. We keep calls from 2022 to 2024
with at least 2,000 words and a Q&A of at least 500 words, and draw them with a fixed seed.

We did not use ECTSum, the usual benchmark for this task, because its transcripts have the Q&A
removed: only 5 of 2,425 have a Q&A section of 300 words or more, so it cannot test H2 or M3.
`scripts/get_ectsum.sh` and `data.source: ectsum` are still there if you want to run H1 on it.

The Q&A split is rule-based (`QA_PATTERNS` in `wtsl/data.py`). It looks for phrases like
"question-and-answer session" or "our first question comes from" after the first 20% of the call.
`scripts/inspect_hf.py` shows a few splits so you can check them.

Transcripts longer than 6,000 words are shortened before any model sees them, with each section
cut in proportion to its length. A fact counts only if its evidence quote is in that shortened
text.

## Outputs

| File | Contents |
|---|---|
| `data_ollama/transcripts.jsonl` | sampled calls, split into `prepared` and `qa` (not in the repo; `prepare` rebuilds it) |
| `data_ollama/facts_gold.csv` | the reviewed facts: polarity, category, section, evidence quote |
| `outputs_ollama/summaries.jsonl` | every summary, with its word count and whether it was cut to 150 words |
| `outputs_ollama/judgments.jsonl` | the judge's verdict for each fact in each summary |
| `outputs_ollama/results/results.md` | all main tables in one file |
| `outputs_ollama/results/*.csv` | every table, with 95% bootstrap CIs and permutation p-values |
| `outputs_ollama/figures/` | figures, as PNG and PDF |

## Method notes

- Retention: a fact scores 1 if present, 0.5 if partial and 0 if absent. Scores are averaged
  within each call, then across calls, so every call counts equally.
- Statistics: 95% bootstrap intervals over calls (2,000 resamples) and paired sign-flip
  permutation tests over calls (10,000 permutations). Comparisons between conditions are paired
  by call.
- Equal length: every prompt asks for at most 150 words, and any longer output is cut back at a
  sentence boundary. M3 gives 75 words to each section. Truncation rates are in
  `summary_lengths.csv`.
- Fact type and location are separate fields, so "raised in Q&A" is never a category of its own.
  H2 compares negative facts with negative facts.
- The judge sees the facts shuffled and without their polarity or category, and it never sees the
  transcript.
- All prompts are in `wtsl/prompts.py`.

## Layout

```
wtsl/                pipeline package
  data.py            loading, Q&A split, sampling
  facts.py           fact drafting and loading reviewed labels
  summarize.py       baseline, M1, M2, M3 at a fixed length
  judge.py           fact-presence judging
  metrics.py         retention, bootstrap CIs, permutation tests, kappa
  analyze.py         tables, results.md, judge validation
  plots.py           figures
  prompts.py         every prompt
  llm.py             Ollama, OpenAI-compatible, Anthropic and mock backends; cache; retries
  cli.py             command-line entry point
configs/ollama.yaml  the configuration used for the results
configs/mock.yaml    offline test configuration
config.yaml          template for hosted APIs (not used for the results; needs your own keys)
scripts/             check_ollama.py, inspect_hf.py, get_ectsum.sh
tests/               pytest suite and three made-up transcripts
LABELING_GUIDE.md    rules for reviewing facts
```

## References

- Cookson, Fathollahi, Grieser and Venugopal (2026). *LLMs and Systematic Measurement Error.* SSRN 7177500.
- Kim, Muhn and Nikolaev (2023). *Bloated Disclosures: Can ChatGPT Help Investors Process Information?* arXiv:2306.10224.
- Mukherjee et al. (2022). *ECTSum: A New Benchmark Dataset for Bullet Point Summarization of Long Earnings Call Transcripts.* EMNLP 2022.
