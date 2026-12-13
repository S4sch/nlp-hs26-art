#!/usr/bin/env bash
# Model 3 prompt variants on the same 500 validation examples (seed 0). Test split only for the final choice, later.
cd "$(dirname "$0")"
PY=../../.venv/bin/python
mkdir -p logs
for args in "--variant zero_shot" "--variant few_shot --k 3" "--variant zero_shot --swap" "--variant few_shot --k 3 --swap" "--variant cot --limit 200"; do
  $PY llm_prompt.py $args --split validation >> logs/llm.log 2>&1
done
echo LLM BATCH1 DONE >> logs/llm.log
