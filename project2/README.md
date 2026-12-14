# Project 2 – Transformers on ART

Task: given two observations (O1, O2), pick the more plausible of two hypotheses (h1, h2). Same dataset as P1
([amarfurt/art-nlp-hs26](https://huggingface.co/datasets/amarfurt/art-nlp-hs26), train 16,801 / validation 1,000 / test 1,532).

Experiment tracking: W&B project [`sascha_ai/art-p2`](https://forge.coreweave.com/wandb/sascha_ai/art-p2), [saved P2 view](https://forge.coreweave.com/wandb/sascha_ai/art-p2?nw=p3uneh07bz9) (built by `make_wandb_view.py`).

## Models

| | Model | Weights |
|---|---|---|
| Model 1 | RoBERTa-base config (12 layers, hidden 768) + multiple-choice head | **random init**, finetuned on ART |
| Model 2 | the same RoBERTa-base config + multiple-choice head | **pretrained** (`FacebookAI/roberta-base`, not trained on ART), finetuned on ART |
| Model 3 | Llama 3.1 8B Instruct (Q8_0, llama.cpp) | prompting only, no training |

Models 1 and 2 share the architecture (layers, hidden size) and the training setup (max length, batch size, schedule, early stopping); the learning rate was tuned per model on validation (M1 3e-5, M2 2e-5).
A smaller pair (BERT-small, `google/bert_uncased_L-4_H-512_A-8`, 4 layers / hidden 512) was run first as a size comparison.

Input format for models 1/2 (one sequence per hypothesis, story order): `<s> o1 </s> h o2 </s>`. Each sequence gets one score,
softmax over the two scores, cross-entropy with the gold choice. No truncation needed (longest input: 65 RoBERTa tokens, 58 BERT tokens).

Model 3 prompt variants: zero-shot, few-shot (3 train examples), chain-of-thought; `swap` = ask a second time with h1/h2 swapped
and average, which removes the position bias (zero-shot alone picks option 2 only 38 % of the time).

## Reference points (validation)

- chance: 50 %
- "pick the shorter hypothesis": 54.4 %, word overlap with O1+O2: 56.1 % (`rule_baselines.py`)
- **hypothesis only** (BERT-small pretrained sees only h, no O1/O2): **71.6 %** → most of what small models get on validation
  comes from cues in the hypotheses, not from reasoning about the story.
- "hard val": the 284 validation examples the hypothesis-only model gets wrong. Stand-in for the adversarially filtered test split
  without touching it.

## Validation results (accuracy %, best epoch)

| Model | Val | Hard val (n=284; LLM: n=157 of them) |
|---|---|---|
| M1 RoBERTa-base random init, lr 3e-5 (3 seeds) | 66.0 ± 0.8 | 34.5 |
| M2 RoBERTa-base pretrained, lr 2e-5 (3 seeds) | **89.0 ± 0.8** | **80.9** |
| BERT-small random init, lr 3e-5 | 66.4 | 30.3 |
| BERT-small pretrained, lr 2e-5 | 76.3 | 45.4 |
| M3 Llama 3.1 8B zero-shot / + swap (n=500) | 83.4 / 91.8 | 76.4 / 87.3 |
| M3 Llama 3.1 8B few-shot 3 / + swap (n=500) | 91.4 / **93.6** | 84.7 / **89.2** |
| M3 Llama 3.1 8B chain-of-thought (n=200) | 81.5 | 76.1 |

Data fraction (val): BERT-small pretrained 10 / 30 / 100 % of train → 69.6 / 71.8 / 76.3; random init → 60.1 / 61.5 / 66.4.

Learning rate for model 1 (RoBERTa-base, random init, seed 0, `run_batch5.sh`): 1e-4 and 3e-4 do not learn at all (train loss
stays at 0.69 = chance, early stop after 3–4 epochs); 3e-5 learns (val loss 0.625). 3e-5 is kept. Because it sits at the lower edge
of the tested range, 1e-5 was run as a validation-only check afterwards (`run_batch6.sh`); it does not change the tested model.

## Test results (evaluated once, 14.12.2026)

Final models fixed beforehand in [`TEST_PLAN.md`](TEST_PLAN.md); expectations written before the test results of models 1 and 3 in
[`../EXPECTATIONS.md`](../EXPECTATIONS.md). Accuracy %, mean ± std over 3 seeds for models 1/2 (`results.py`). Train and val at
the best epoch (lowest val loss = the tested checkpoint); train accuracy is the running average during that epoch.

| Model | Train | Val | Hard val | **Test** (n=1532) |
|---|---|---|---|---|
| M1 RoBERTa-base random init (lr 3e-5) | 67.7 ± 3.2 | 66.0 ± 0.8 | 34.5 ± 0.9 | **54.4 ± 1.5** |
| M2 RoBERTa-base pretrained (lr 2e-5) | 80.6 ± 8.4 | 89.0 ± 0.8 | 80.9 ± 1.4 | **65.6 ± 1.9** |
| M3 Llama 3.1 8B few-shot 3 + swap (no training) | – | 93.6 | 89.2 | **83.1** |
| chance | 50 | 50 | 50 | 50 |

- All models drop on the adversarially filtered test split. The finetuned models drop most (M2: −23 points), the LLM least (−10):
  it never saw the training data, so it could not learn the dataset's surface cues.
- Pretraining still matters on test: +11 points for the same architecture and hyperparameters (M2 vs M1).
- Hard val (the examples a hypothesis-only model gets wrong) ranks the models correctly but overestimates the test accuracy of
  models that learned cues (M2: 80.9 vs 65.6).
- Option swap removes the LLM's position bias: on test it picks option 2 in 49 % of the cases.

## Files

- `train_mc.py` – finetune models 1/2 (`--init random|pretrained`, `--base`, `--format story|hyp_only`, `--train_fraction`, `--seed`);
  `--run runs/<name> --test` evaluates a finished run's best checkpoint on the test split.
- `llm_prompt.py` – model 3 via a local llama.cpp server (`--variant zero_shot|few_shot|cot`, `--swap`).
- `rule_baselines.py` – length and word-overlap rules.
- `hard_val.py` – val and hard-val accuracy of every run (`--wandb` writes `hard_val/acc` into the W&B summaries).
- `run_batch*.sh`, `run_llm_batch1.sh` – the exact commands of every run (batch 1: lr sweep + hypothesis-only baseline,
  batch 2: data fraction, batch 3: RoBERTa-base pair, batch 4: seeds 1+2, batch 5/6: learning rate check for model 1).
- `run_test.sh` – the one-time test evaluation; `results.py` – final table; `examples.py` – example stories for the slides.
- `sync_wandb.sh` – upload offline runs to W&B.

Runs were trained on CPU (no GPU available); ~5 min/epoch for BERT-small, ~19 min/epoch for RoBERTa-base.
