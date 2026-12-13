#!/usr/bin/env bash
# Batch 3 (12.12): bigger pair, RoBERTa-base (12 layers, hidden 768), pretrained vs random init. Online W&B.
cd "$(dirname "$0")"
PY=../../.venv/bin/python
mkdir -p logs
nice -n 10 $PY train_mc.py --base FacebookAI/roberta-base --init pretrained --lr 2e-5 --epochs 5 --threads 32 --wandb online --group roberta-base --name m2-roberta-base-pretrained-lr2e-5 > logs/batch3_a.log 2>&1 &
nice -n 10 $PY train_mc.py --base FacebookAI/roberta-base --init random --lr 3e-5 --epochs 8 --threads 32 --wandb online --group roberta-base --name m1-roberta-base-random-lr3e-5 > logs/batch3_b.log 2>&1 &
wait
