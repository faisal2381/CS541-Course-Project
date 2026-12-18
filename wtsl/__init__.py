"""What the Summary Leaves Out: measuring and reducing omitted bad news in LLM
summaries of earnings calls (CS541A, Fall 2026)."""

__version__ = "0.1.0"

NEG_CATEGORIES = [
    "guidance_cut",
    "revenue_margin_miss",
    "segment_weakness",
    "new_risk_headwind",
    "other_negative",
]
POS_CATEGORIES = [
    "guidance_raise",
    "revenue_margin_beat",
    "segment_strength",
    "other_positive",
]
ALL_CATEGORIES = NEG_CATEGORIES + POS_CATEGORIES
CONDITIONS = ["baseline", "m1_require_risks", "m2_two_pass", "m3_split_sections"]
