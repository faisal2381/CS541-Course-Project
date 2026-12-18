"""Check your Gemini key and print the model names it can use.

    python scripts/list_models.py                         # list models
    python scripts/list_models.py --test gemini-x-flash   # send a one-line test request

Reads GEMINI_API_KEY from the .env file in the project folder (or the environment).
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # so .env is found wherever you run this from

from openai import OpenAI  # noqa: E402

from wtsl.llm import load_env_file  # noqa: E402

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

ap = argparse.ArgumentParser()
ap.add_argument("--test", help="model name to send a short test request to")
args = ap.parse_args()

load_env_file(".env")
key = os.environ.get("GEMINI_API_KEY", "").strip()
if not key or key.startswith("paste-"):
    sys.exit("No GEMINI_API_KEY found. Copy .env.example to .env and paste your key after the = sign.")

client = OpenAI(api_key=key, base_url=BASE_URL)

if args.test:
    resp = client.chat.completions.create(
        model=args.test, max_tokens=2000, reasoning_effort="low",
        messages=[{"role": "user", "content": "Reply with exactly: OK"}])
    print(f"{args.test} replied: {resp.choices[0].message.content!r}")
    sys.exit(0)

names = sorted(m.id.removeprefix("models/") for m in client.models.list())
gemini = [n for n in names if n.startswith("gemini")]
print("Key works. Gemini models available to this key:\n")
for n in gemini:
    tag = "  <- flash-lite" if "flash-lite" in n else "  <- flash" if "flash" in n else ""
    print(f"  {n}{tag}")
print("\nPut one 'flash' and one 'flash-lite' name into configs/gemini.yaml "
      "(prefer the newest stable ones, without 'preview' or 'exp' if possible).\n"
      "Then test one:  python scripts/list_models.py --test <name>")
