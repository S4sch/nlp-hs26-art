#!/usr/bin/env bash
# Batch 4 (12.12): seeds 1 + 2 for the final RoBERTa-base pair (seed 0 = batch 3). Online W&B.
cd "$(dirname "$0")"
PY=../../.venv/bin/python
mkdir -p logs
for s in 1 2; do
  nice -n 10 $PY train_mc.py --base FacebookAI/roberta-base --init pretrained --lr 2e-5 --epochs 5 --seed $s --threads 24 --wandb online --group roberta-base --name m2-roberta-base-pretrained-lr2e-5-seed$s > logs/batch4_m2_s$s.log 2>&1 &
  nice -n 10 $PY train_mc.py --base FacebookAI/roberta-base --init random --lr 3e-5 --epochs 6 --seed $s --threads 24 --wandb online --group roberta-base --name m1-roberta-base-random-lr3e-5-seed$s > logs/batch4_m1_s$s.log 2>&1 &
done
wait
