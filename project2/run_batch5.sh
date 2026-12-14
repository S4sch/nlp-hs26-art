#!/usr/bin/env bash
# Batch 5 (14.12): lr check for model 1 (RoBERTa-base config, random init). 3e-5 (batch 3/4) is a typical lr for *pretrained*
# weights; random weights usually need a larger one. Same model config as model 2; only the lr differs. Online W&B.
cd "$(dirname "$0")"
PY=../../.venv/bin/python
mkdir -p logs
for lr in 1e-4 3e-4; do
  nice -n 10 $PY train_mc.py --base FacebookAI/roberta-base --init random --lr $lr --epochs 6 --seed 0 --threads 48 --wandb online --group roberta-base --name m1-roberta-base-random-lr$lr > logs/batch5_m1_lr$lr.log 2>&1 &
done
wait
