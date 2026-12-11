#!/usr/bin/env bash
# Batch 1 (11.12): model 2 lr sweep, model 1 lr sweep, hypothesis-only baseline. Two chains in parallel, 16 threads each.
cd "$(dirname "$0")"
PY=../../.venv/bin/python
rm -rf runs/smoke
chain_a() {
  for lr in 5e-5 2e-5 1e-4; do
    nice -n 10 $PY train_mc.py --init pretrained --lr $lr --epochs 6 --group model2-pretrained --name m2-pretrained-lr$lr
  done
  nice -n 10 $PY train_mc.py --init pretrained --format hyp_only --lr 5e-5 --epochs 6 --group baselines --name baseline-hyp-only-pretrained
}
chain_b() {
  for lr in 1e-4 3e-4 3e-5; do
    nice -n 10 $PY train_mc.py --init random --lr $lr --epochs 10 --group model1-random --name m1-random-lr$lr
  done
}
mkdir -p logs
chain_a > logs/chain_a.log 2>&1 &
chain_b > logs/chain_b.log 2>&1 &
wait
echo BATCH1 DONE >> logs/chain_a.log
