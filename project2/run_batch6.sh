#!/usr/bin/env bash
# Batch 6 (14.12): lr 1e-4 and 3e-4 did not learn at all for model 1 (train loss stays at 0.69), so 3e-5 is the best value and
# sits at the lower edge of the tested range. Validation-only check one step further down (1e-5). Does not change the final
# model 1 (chosen and tested per TEST_PLAN.md).
cd "$(dirname "$0")"
PY=../../.venv/bin/python
mkdir -p logs
nice -n 10 $PY train_mc.py --base FacebookAI/roberta-base --init random --lr 1e-5 --epochs 6 --seed 0 --threads 64 --wandb online --group roberta-base --name m1-roberta-base-random-lr1e-5 > logs/batch6_m1_lr1e-5.log 2>&1
