# Test plan (fixed 14.12.2026 before any test evaluation)

The test split (1,532 examples) is evaluated **once**, only for the final models below. No model, prompt or hyperparameter
is changed after seeing test results.

| | Final model | Chosen on |
|---|---|---|
| Model 1 | RoBERTa-base config, random init, finetuned; 3 seeds. lr = the best of 3e-5 / 1e-4 / 3e-4 by validation loss (seed 0, batch 5); if 1e-4 or 3e-4 wins, seeds 1+2 are rerun with it | validation |
| Model 2 | RoBERTa-base pretrained (`FacebookAI/roberta-base`), finetuned, lr 2e-5; 3 seeds (0, 1, 2); best epoch by validation loss | validation |
| Model 3 | Llama 3.1 8B Instruct Q8_0, few-shot (3 train examples) + option swap | validation (n=500) + hard val |

Reported: test accuracy (mean ± spread over seeds for models 1/2), next to validation and hard-val accuracy.
Commands: `run_test.sh`.
