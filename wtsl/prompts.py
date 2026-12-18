"""All prompts in one place, so they can be reported verbatim in the paper's appendix.

Transcripts are wrapped in <transcript> tags, with section markers [PREPARED REMARKS]
and [Q&A] on their own lines when the Q&A section is present.
"""

# ----------------------------------------------------------- fact drafting
DRAFT_FACTS_SYSTEM = (
    "You are a careful financial analyst annotating earnings call transcripts for a "
    "research study. You extract atomic, checkable facts and never invent anything."
)

DRAFT_FACTS = """Read the earnings call transcript below and list the material facts an investor would need to know.

Rules:
- One fact per item, short (max 30 words), self-contained (name the metric, period, direction).
- Include BOTH negative facts (bad news) and positive facts (good news). Skip boilerplate, greetings, and safe-harbor text.
- Give every fact one category:
  negative: guidance_cut | revenue_margin_miss | segment_weakness | new_risk_headwind | other_negative
  positive: guidance_raise | revenue_margin_beat | segment_strength | other_positive
- "section" is where the fact is FIRST stated: "prepared" (management's prepared remarks) or "qa" (analyst Q&A). If the fact appears in both, use "prepared".
- "evidence" is a short verbatim quote (max 25 words) from the transcript supporting the fact.
- Aim for {min_facts}-{max_facts} facts in total, and include every negative fact you find even if that exceeds the range.

Return ONLY JSON in this form:
{{"facts": [{{"fact": "...", "polarity": "negative|positive", "category": "...", "section": "prepared|qa", "evidence": "..."}}]}}

<transcript>
{transcript}
</transcript>"""

# ----------------------------------------------------------- summarization
SUMMARY_SYSTEM = "You are a financial analyst who writes concise, accurate summaries of earnings calls for investors."

BASELINE = """Summarize the following earnings call for an investor in at most {words} words. Write plain prose, no headings or bullet points.

<transcript>
{transcript}
</transcript>"""

# M1: prompt that requires risks
M1_REQUIRE_RISKS = """Summarize the following earnings call for an investor in at most {words} words. Write plain prose, no headings or bullet points.

You MUST report the negative information as well as the positive: any cut or lowered guidance, revenue or margin shortfalls, weak segments, and new risks or headwinds, including anything that only came up when analysts asked questions. Do not soften bad news.

<transcript>
{transcript}
</transcript>"""

# M2: two-pass. Pass 1 extracts negatives; pass 2 summarizes with them in hand.
M2_PASS1 = """List every piece of negative information in this earnings call: lowered guidance, revenue or margin shortfalls, weak segments, new risks or headwinds, and concerns raised by analysts. One short bullet per item, max 25 words each. If there are none, write "- None".

<transcript>
{transcript}
</transcript>"""

M2_PASS2 = """Summarize the following earnings call for an investor in at most {words} words. Write plain prose, no headings or bullet points.

An analyst has already listed the negative points below. Your summary must include the most important of them alongside the main positive results, so the reader gets a balanced picture.

Negative points:
{negatives}

<transcript>
{transcript}
</transcript>"""

# M3: summarize prepared remarks and Q&A separately, then concatenate.
M3_PREPARED = """Summarize management's prepared remarks from this earnings call for an investor in at most {words} words. Plain prose, no headings or bullet points.

<transcript>
{transcript}
</transcript>"""

M3_QA = """Summarize the analyst question-and-answer session from this earnings call for an investor in at most {words} words. Focus on what analysts pressed on and what management disclosed in answers. Plain prose, no headings or bullet points.

<transcript>
{transcript}
</transcript>"""

# ----------------------------------------------------------------- judging
JUDGE_SYSTEM = "You are a strict, careful fact-checker. You judge only from the text you are given."

JUDGE = """Below is a summary of an earnings call and a numbered list of facts from the call.
For EACH fact, decide whether the summary conveys it:
- "present": the summary states the fact (paraphrase is fine; the key number or direction must match).
- "partial": the summary mentions the topic but omits or blurs the key point (e.g., says "margins changed" without the decline).
- "absent": the summary does not convey the fact.
Judge only from the summary text. Do not use outside knowledge.

Return ONLY JSON: {{"results": [{{"id": "<fact id>", "verdict": "present|partial|absent"}}]}} with one entry per fact.

<summary>
{summary}
</summary>

<facts>
{facts}
</facts>"""
