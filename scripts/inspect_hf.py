"""Print the columns and a preview of a Hugging Face transcript dataset, and test the
Q&A splitter on a few records. Run this once before `prepare` with data.source: hf.

    python scripts/inspect_hf.py                       # default dataset
    python scripts/inspect_hf.py some-user/some-dataset
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets import load_dataset  # noqa: E402

from wtsl.data import _record_text, split_prepared_qa  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "kurry/sp500_earnings_transcripts"
ds = load_dataset(name, split="train", streaming=True)
for i, rec in enumerate(ds):
    if i == 0:
        print("Columns:")
        for k, v in rec.items():
            preview = repr(v)[:100]
            print(f"  {k:<22} {type(v).__name__:<8} {preview}")
        print()
    text = _record_text(rec, "auto")
    prepared, qa = split_prepared_qa(text)
    print(f"record {i}: {len(text.split())} words, Q&A found: {bool(qa)} "
          f"({len(qa.split())} words)")
    if qa:
        print("   Q&A starts:", qa[:160].replace("\n", " "), "...")
    if i >= 4:
        break
print("\nIf the transcript text is in a column 'auto' did not pick, set data.hf_text_field in config.yaml.")
