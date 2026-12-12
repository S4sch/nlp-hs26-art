#!/usr/bin/env bash
# Batch 2 (12.12): data-fraction runs (10 % / 30 %) for the best lr of model 1 and model 2 (100 % = batch 1). Logged online.
cd "$(dirname "$0")"
PY=../../.venv/bin/python
mkdir -p logs
chain_a() { for f in 0.1 0.3; do nice -n 10 $PY train_mc.py --init pretrained --lr 2e-5 --epochs 10 --train_fraction $f --wandb online --group data-fraction --name m2-pretrained-lr2e-5-data${f/0./}0pct; done; }
chain_b() { for f in 0.1 0.3; do nice -n 10 $PY train_mc.py --init random --lr 3e-5 --epochs 10 --train_fraction $f --wandb online --group data-fraction --name m1-random-lr3e-5-data${f/0./}0pct; done; }
chain_a > logs/batch2_a.log 2>&1 &
chain_b > logs/batch2_b.log 2>&1 &
wait
echo BATCH2 DONE >> logs/batch2_a.log
