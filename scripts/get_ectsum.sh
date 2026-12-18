#!/usr/bin/env bash
# Download ECTSum (Mukherjee et al., EMNLP 2022) into data/ECTSum.
# Note: ECTSum transcripts contain prepared remarks only (no analyst Q&A).
set -euo pipefail
mkdir -p data
if [ ! -d data/ECTSum ]; then
  git clone --depth 1 https://github.com/rajdeep345/ECTSum.git data/ECTSum
fi
echo "Test-set transcripts: $(ls data/ECTSum/data/final/test/ects | wc -l)"
