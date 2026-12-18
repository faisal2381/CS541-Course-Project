# Labeling guide

You review the LLM-drafted facts in `data/facts_review.csv` and save the corrected file as
`data/facts_gold.csv`. That file is the ground truth for every number in the paper, so
both of you should follow the same rules.

## Workflow

1. **Calibrate first.** Both of you review the same 5–10 transcripts independently, then compare
   and agree on the disagreements. Write down any new rule here.
2. **Split the rest.** Each person reviews half.
3. For every row, open the transcript (`data/transcripts.jsonl`, or search the `evidence` quote)
   and do the following:
   - **Wrong or unsupported fact:** set `keep` to `N`.
   - **Wrong polarity, category or section:** fix it.
   - **Vague wording:** edit `fact` so it is atomic and checkable.
   - **Missed fact, especially bad news:** add a new row and leave `fact_id` empty (it gets one
     automatically). Missing negatives matter most, because they are what the study measures.
4. Rows with `evidence_found = N` mean the quote wasn't found verbatim, so check those first.
   The drafter may have paraphrased or invented it.

## What counts as a fact

- One claim, about one metric, period or event. "Revenue rose 9% to $1.42B and margin fell 180bp"
  becomes **two** facts.
- Material to an investor. Skip greetings, safe-harbor text, mission statements and vague optimism
  ("we remain confident...").
- Write it so it can be checked against a summary: name the metric and direction, and give the number
  when there is one.

## Polarity

- **Negative:** news that is bad for the company's value or outlook, even when stated neutrally
  ("we now expect EPS of $4.30–4.45", if the previous range was higher).
- **Positive:** news that is good for it.
- **Mixed or neutral** (e.g. "revenue in line with expectations"): leave it out rather than forcing a label.

## Categories

| Category | Use for | Example |
|---|---|---|
| `guidance_cut` | Lowered or below-consensus outlook; withdrawn guidance | "Lowering FY revenue guidance to $5.45–5.55B from $5.6–5.7B" |
| `revenue_margin_miss` | Revenue, profit, EPS or margin declines or shortfalls | "Gross margin declined 180bp to 27.4%" |
| `segment_weakness` | One business unit, product or region doing badly | "Laundry segment sales down 11%" |
| `new_risk_headwind` | Forward-looking risks, cost pressures, regulation, customer losses | "Steel costs hedged ~8% higher for 2025" |
| `other_negative` | Bad news that fits none of the above | "Shelf space at a major retailer cut by a third" |
| `guidance_raise` | Raised or above-consensus outlook | "Raising FY revenue guidance to $2.48–2.50B" |
| `revenue_margin_beat` | Revenue, profit, EPS or margin growth or beats | "Revenue up 18% to $612M" |
| `segment_strength` | One unit, product or region doing well | "Intermodal volumes up 12%" |
| `other_positive` | Good news that fits none of the above | "Record 410 new enterprise customers" |

## Section

- `prepared`: the fact is first stated in management's prepared remarks.
- `qa`: the fact first comes out in the analyst Q&A. If management says it in the remarks and
  repeats it in Q&A, it's `prepared`. Only bad news that **comes out in Q&A** is `qa`. These
  rows are what H2 tests.

The pipeline treats "raised only in Q&A" as this `section` field, not as a category. A guidance cut
that comes out in Q&A is `guidance_cut` + `qa`, so it counts in both analyses.

## Time budget

About 10–15 minutes per transcript when correcting drafts. Track your time; it goes in the paper.
