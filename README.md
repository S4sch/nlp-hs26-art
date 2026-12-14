# NLP HS26 – Abductive Commonsense Reasoning (ART)

HSLU NLP course projects (HS26, A. Marfurt).

Task: given two observations (O1, O2), pick the more plausible of two hypotheses (h1, h2).
Dataset: [amarfurt/art-nlp-hs26](https://huggingface.co/datasets/amarfurt/art-nlp-hs26) (train 16,801 / validation 1,000 / test 1,532).

- `project1/` – word embeddings + MLP, and frozen embeddings + 2-layer GRU (done, see below)
- `project2/` – Transformers: random init vs pretrained RoBERTa-base, and Llama 3.1 8B prompting (see below)
- `EXPECTATIONS.md` – what I expected before the experiments, and (since 02.11.2026) what came out

Experiment tracking: Weights & Biases, project `sascha_ai/art-p1`, [saved P1 view](https://forge.coreweave.com/wandb/sascha_ai/art-p1?nw=5rz8ixg85cb);
project `sascha_ai/art-p2`, [saved P2 view](https://forge.coreweave.com/wandb/sascha_ai/art-p2?nw=p3uneh07bz9).

## Project 1 at a glance

Final models, chosen on the validation split (lowest mean validation loss over 3 seeds), then tested **once** on the test split
(plan fixed before testing: [`project1/final/TEST_PLAN.md`](project1/final/TEST_PLAN.md)). Mean over 3 seeds, accuracy in %.

| | Model | Val acc | Val loss | **Test acc** | Test loss |
|---|---|---|---|---|---|
| Arch 1 | mean GloVe 300d (stopwords removed) of O1, O2, h (900 numbers) → MLP 512 ReLU, dropout 0.2; Adam lr 3e-4 | 71.5 | 0.555 | **53.1** | 0.98 |
| Arch 2 | O1 → h → O2 as one sequence (frozen GloVe 300d, part ids) → 2-layer GRU 128 → MLP 128 ReLU; Adam lr 3e-3, batch 64 | 70.1 | 0.561 | **53.5** | 0.87 |
| Chance | | 50 | 0.693 | 50 | 0.693 |

The test split is much harder than validation: validation is drawn like the training data, the test split was adversarially
filtered (the wrong hypothesis was picked to fool simple models). The models learned surface cues that work on validation and
not on test, e.g. "pick the shorter hypothesis" is right 57 % of the time on validation and 50 % on test.
Details, all ~190 runs and how to reproduce: [`project1/README.md`](project1/README.md).


## Project 2 at a glance

Accuracy in % (models 1/2: mean over 3 seeds). "Hard val" = the 284 validation examples a hypothesis-only model gets wrong.
The test split was evaluated once for the final models.

| | Model | Val | Hard val | **Test** |
|---|---|---|---|---|
| Model 1 | RoBERTa-base config, random init, finetuned | 66.0 | 34.5 | **54.4** |
| Model 2 | RoBERTa-base pretrained, finetuned (same architecture and training setup as model 1; lr tuned per model) | 89.0 | 80.9 | **65.6** |
| Model 3 | Llama 3.1 8B Instruct, 3-shot prompt + option swap, no training | 93.6 | 89.2 | **83.1** |
| Baseline | hypothesis only (no O1/O2) | 71.6 | 0 (by definition) | – |

Pretraining matters (+23 points on val, +11 on test at the same size), but both finetuned models lose a lot on the
adversarially filtered test split; the LLM, which never saw the training data, loses least. Details and all runs: [`project2/README.md`](project2/README.md).

## How the experiments were made: AI Experiment Studio

I did not write a training script per experiment. The models are built as graphs in my own experiment studio: pick the blocks,
switch preprocessing steps on/off, set the training options; the studio checks the shapes, generates the code from the graph,
trains, and logs every run (locally and to W&B). Each run's `config.json` is the full design.
The Studio itself was written by my coding agent env in OpenClaw, with mostly Claude. Instead of changing the code, i can change the settings and composition of the model within that studio and it automatically creates the code output and training runs for it. That also allows me to quickly make a few experiments.

Arch 1 final as a graph (O1, O2, h → mean over words → join, 900 numbers → MLP 512 → score):

![Arch 1 final in the studio](project1/docs/studio-arch1-model.png)

The preprocessing, step by step on a real example (stopwords crossed out), and what the model receives:

![Inputs page](project1/docs/studio-arch1-inputs.png)

The code generated from the graph, next to the raw design:

![Code page](project1/docs/studio-arch1-code.png)

Arch 2 final (O1 → h → O2 joined into one sequence → 2-layer GRU → MLP → score): [screenshot](project1/docs/studio-arch2-model.png)
