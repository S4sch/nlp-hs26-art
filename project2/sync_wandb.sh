#!/usr/bin/env bash
# Upload the offline W&B runs of P2 to sascha_ai/art-p2. Asks for the W&B API key once (wandb login), then syncs every
# offline run that is not synced yet (wandb marks synced runs, so running this again only uploads new runs).
set -e
cd "$(dirname "$0")"
WB=../../.venv/bin/wandb
../../.venv/bin/python -c "import wandb,sys; sys.exit(0 if wandb.api.api_key else 1)" || $WB login
for d in runs/*/wandb/offline-run-*; do
  ls "$d"/*.synced >/dev/null 2>&1 && continue
  echo "== $d"; $WB sync "$d"
done
echo "done: https://forge.coreweave.com/wandb/sascha_ai/art-p2"
