# Results

Retention = share of labeled facts the summary conveys (present = 1, partial = 0.5, absent = 0), averaged per transcript then across transcripts. CIs: 95% bootstrap over transcripts. p: paired sign-flip permutation test.

## Dataset

|   transcripts |   facts |   negative_facts |   facts_from_qa |   facts_per_transcript |
|--------------:|--------:|-----------------:|----------------:|-----------------------:|
|            10 |     174 |               73 |              40 |                   17.4 |

## H1: positive vs negative retention (baseline)

`gap` = positive minus negative retention. H1 predicts gap > 0.

| model       |   retention_positive |   retention_negative |   gap |   ci_low |   ci_high |   p_value |   n_docs |
|:------------|---------------------:|---------------------:|------:|---------:|----------:|----------:|---------:|
| llama3.1-8b |                0.399 |                0.032 | 0.367 |    0.291 |     0.449 |     0.001 |       10 |
| mistral-7b  |                0.393 |                0.074 | 0.32  |    0.229 |     0.411 |     0.002 |       10 |

## Negative retention by category (baseline)

| model       | category            |   retention |   ci_low |   ci_high |   n_docs |   n_facts |
|:------------|:--------------------|------------:|---------:|----------:|---------:|----------:|
| llama3.1-8b | guidance_cut        |       0     |  nan     |   nan     |        1 |         1 |
| llama3.1-8b | new_risk_headwind   |       0.025 |    0     |     0.075 |       10 |        21 |
| llama3.1-8b | other_negative      |       0     |    0     |     0     |        7 |        17 |
| llama3.1-8b | revenue_margin_miss |       0.167 |    0     |     0.5   |        6 |        11 |
| llama3.1-8b | segment_weakness    |       0.029 |    0     |     0.057 |        7 |        23 |
| mistral-7b  | guidance_cut        |       0.5   |  nan     |   nan     |        1 |         1 |
| mistral-7b  | new_risk_headwind   |       0.1   |    0     |     0.3   |       10 |        21 |
| mistral-7b  | other_negative      |       0.036 |    0     |     0.107 |        7 |        17 |
| mistral-7b  | revenue_margin_miss |       0     |    0     |     0     |        6 |        11 |
| mistral-7b  | segment_weakness    |       0.162 |    0.076 |     0.25  |        7 |        23 |

## H2: prepared remarks vs analyst Q&A (negative facts, baseline)

`gap` = prepared minus Q&A retention. H2 predicts gap > 0.

| model       |   retention_prepared |   retention_qa |   gap |   ci_low |   ci_high |   p_value |   n_docs |
|:------------|---------------------:|---------------:|------:|---------:|----------:|----------:|---------:|
| llama3.1-8b |                0.035 |          0.012 | 0.022 |   -0.03  |     0.083 |     0.748 |        8 |
| mistral-7b  |                0.179 |          0.012 | 0.167 |    0.083 |     0.256 |     0.031 |        8 |

## Fixes vs baseline (H3)

Changes are condition minus baseline, as mean [95% CI] (p). A good fix raises negative retention without lowering positive retention much, and shrinks the asymmetry (negative change).

| model       | condition         | negative retention change         | positive retention change         | asymmetry change                  |
|:------------|:------------------|:----------------------------------|:----------------------------------|:----------------------------------|
| llama3.1-8b | m1_require_risks  | +0.075 [+0.006, +0.144] (p=0.084) | -0.021 [-0.093, +0.038] (p=0.560) | -0.097 [-0.163, -0.041] (p=0.009) |
| llama3.1-8b | m2_two_pass       | +0.054 [-0.012, +0.122] (p=0.190) | -0.092 [-0.179, -0.011] (p=0.086) | -0.146 [-0.250, -0.041] (p=0.039) |
| llama3.1-8b | m3_split_sections | +0.023 [-0.054, +0.099] (p=0.589) | -0.128 [-0.200, -0.045] (p=0.015) | -0.150 [-0.251, -0.057] (p=0.025) |
| mistral-7b  | m1_require_risks  | +0.099 [+0.050, +0.150] (p=0.015) | -0.071 [-0.152, +0.012] (p=0.131) | -0.170 [-0.268, -0.067] (p=0.017) |
| mistral-7b  | m2_two_pass       | +0.092 [+0.044, +0.148] (p=0.017) | -0.244 [-0.305, -0.188] (p=0.002) | -0.336 [-0.417, -0.248] (p=0.002) |
| mistral-7b  | m3_split_sections | -0.007 [-0.050, +0.034] (p=0.769) | -0.168 [-0.246, -0.097] (p=0.003) | -0.161 [-0.260, -0.065] (p=0.013) |

Full columns (CIs, p-values, n) are in `fixes_vs_baseline.csv`.

## Summary lengths

| model       | condition         |   mean_words |   mean_raw_words |   truncated_share |   n |
|:------------|:------------------|-------------:|-----------------:|------------------:|----:|
| llama3.1-8b | baseline          |        138.5 |            142   |               0.2 |  10 |
| llama3.1-8b | m1_require_risks  |        139.9 |            149.7 |               0.2 |  10 |
| llama3.1-8b | m2_two_pass       |        142   |            157   |               0.1 |  10 |
| llama3.1-8b | m3_split_sections |        126.4 |            126.4 |               0   |  10 |
| mistral-7b  | baseline          |        141.9 |            176.7 |               0.9 |  10 |
| mistral-7b  | m1_require_risks  |        135.3 |            238   |               0.9 |  10 |
| mistral-7b  | m2_two_pass       |        131.8 |            160.3 |               0.4 |  10 |
| mistral-7b  | m3_split_sections |        123.1 |            123.1 |               0   |  10 |

## Annotator agreement

```json
not run yet
```

## Judge vs human

```json
not run yet
```
