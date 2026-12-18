# Results

Retention = share of labeled facts the summary conveys (present = 1, partial = 0.5, absent = 0), averaged per transcript then across transcripts. CIs: 95% bootstrap over transcripts. p: paired sign-flip permutation test.

## Dataset

|   transcripts |   facts |   negative_facts |   facts_from_qa |   facts_per_transcript |
|--------------:|--------:|-----------------:|----------------:|-----------------------:|
|             3 |      26 |               12 |               6 |                  8.667 |

## H1: positive vs negative retention (baseline)

`gap` = positive minus negative retention. H1 predicts gap > 0.

| model   |   retention_positive |   retention_negative |   gap |   ci_low |   ci_high |   p_value |   n_docs |
|:--------|---------------------:|---------------------:|------:|---------:|----------:|----------:|---------:|
| mock-a  |                    1 |                0.396 | 0.604 |        0 |         1 |     0.493 |        3 |
| mock-b  |                    1 |                0.396 | 0.604 |        0 |         1 |     0.493 |        3 |

## Negative retention by category (baseline)

| model   | category            |   retention |   ci_low |   ci_high |   n_docs |   n_facts |
|:--------|:--------------------|------------:|---------:|----------:|---------:|----------:|
| mock-a  | guidance_cut        |       0.688 |    0.375 |         1 |        2 |         5 |
| mock-a  | new_risk_headwind   |       0     |  nan     |       nan |        1 |         1 |
| mock-a  | other_negative      |       0     |  nan     |       nan |        1 |         2 |
| mock-a  | revenue_margin_miss |       0.333 |    0     |         1 |        3 |         4 |
| mock-b  | guidance_cut        |       0.688 |    0.375 |         1 |        2 |         5 |
| mock-b  | new_risk_headwind   |       0     |  nan     |       nan |        1 |         1 |
| mock-b  | other_negative      |       0     |  nan     |       nan |        1 |         2 |
| mock-b  | revenue_margin_miss |       0.333 |    0     |         1 |        3 |         4 |

## H2: prepared remarks vs analyst Q&A (negative facts, baseline)

`gap` = prepared minus Q&A retention. H2 predicts gap > 0.

| model   |   retention_prepared |   retention_qa |   gap |   ci_low |   ci_high |   p_value |   n_docs |
|:--------|---------------------:|---------------:|------:|---------:|----------:|----------:|---------:|
| mock-a  |                0.375 |              0 | 0.375 |      nan |       nan |         1 |        1 |
| mock-b  |                0.375 |              0 | 0.375 |      nan |       nan |         1 |        1 |

## Fixes vs baseline (H3)

Changes are condition minus baseline, as mean [95% CI] (p). A good fix raises negative retention without lowering positive retention much, and shrinks the asymmetry (negative change).

| model   | condition         | negative retention change         | positive retention change         | asymmetry change                  |
|:--------|:------------------|:----------------------------------|:----------------------------------|:----------------------------------|
| mock-a  | m1_require_risks  | +0.562 [+0.000, +1.000] (p=0.493) | -0.476 [-1.000, +0.000] (p=0.493) | -1.039 [-1.688, +0.000] (p=0.499) |
| mock-a  | m2_two_pass       | +0.562 [+0.000, +1.000] (p=0.499) | -0.476 [-1.000, +0.000] (p=0.503) | -1.039 [-1.688, +0.000] (p=0.497) |
| mock-a  | m3_split_sections | -0.031 [-0.062, +0.000] (p=1.000) | -0.268 [-0.286, -0.250] (p=0.505) | -0.237 [-0.286, -0.188] (p=0.495) |
| mock-b  | m1_require_risks  | +0.562 [+0.000, +1.000] (p=0.503) | -0.476 [-1.000, +0.000] (p=0.498) | -1.039 [-1.688, +0.000] (p=0.505) |
| mock-b  | m2_two_pass       | +0.562 [+0.000, +1.000] (p=0.507) | -0.476 [-1.000, +0.000] (p=0.497) | -1.039 [-1.688, +0.000] (p=0.495) |
| mock-b  | m3_split_sections | -0.031 [-0.062, +0.000] (p=1.000) | -0.268 [-0.286, -0.250] (p=0.502) | -0.237 [-0.286, -0.188] (p=0.497) |

Full columns (CIs, p-values, n) are in `fixes_vs_baseline.csv`.

## Summary lengths

| model   | condition         |   mean_words |   mean_raw_words |   truncated_share |   n |
|:--------|:------------------|-------------:|-----------------:|------------------:|----:|
| mock-a  | baseline          |      143     |            182   |             0.667 |   3 |
| mock-a  | m1_require_risks  |      141.667 |            178   |             0.667 |   3 |
| mock-a  | m2_two_pass       |      141.667 |            178   |             0.667 |   3 |
| mock-a  | m3_split_sections |      124.5   |            124.5 |             0     |   2 |
| mock-b  | baseline          |      143     |            182   |             0.667 |   3 |
| mock-b  | m1_require_risks  |      141.667 |            178   |             0.667 |   3 |
| mock-b  | m2_two_pass       |      141.667 |            178   |             0.667 |   3 |
| mock-b  | m3_split_sections |      124.5   |            124.5 |             0     |   2 |

## Annotator agreement

```json
not run yet
```

## Judge vs human

```json
not run yet
```
