#!/usr/bin/env bash
# One-time test evaluation of the final models (see TEST_PLAN.md).  Usage: ./run_test.sh m2|m3|m1 <m1-lr>
cd "$(dirname "$0")"
PY=../../.venv/bin/python
mkdir -p logs
case "$1" in
  m3) $PY llm_prompt.py --variant few_shot --k 3 --swap --split test --limit 0 --wandb online > logs/test_m3.log 2>&1 ;;
  m2) for r in m2-roberta-base-pretrained-lr2e-5 m2-roberta-base-pretrained-lr2e-5-seed1 m2-roberta-base-pretrained-lr2e-5-seed2; do
        $PY train_mc.py --run runs/$r --test --threads 32 >> logs/test_m2.log 2>&1; done ;;
  m1) lr=${2:-3e-5}
      for r in m1-roberta-base-random-lr$lr m1-roberta-base-random-lr$lr-seed1 m1-roberta-base-random-lr$lr-seed2; do
        $PY train_mc.py --run runs/$r --test --threads 32 >> logs/test_m1.log 2>&1; done ;;
esac
