# Expectations

Written on 14.10.2026
Metric: test accuracy. Random baseline: 50%.

## Why this task is hard
- The dataset was filtered to keep only pairs that BERT could not solve, and even fine-tuned BERT did not do well on it.
- h- was made by editing up to 5 words of h+, so the two hypotheses are often very similar.
- It takes commonsense and cause/time reasoning, which static word embeddings don't capture well.

## Project 1

### Architecture 1: word embeddings + 2-layer ReLU classifier
**Expected test accuracy: 55%**

Static word vectors carry no context, so the classifier can mostly use surface cues
(like for example word overlap with O2, negations). If BERT struggled with this data, this model will likely land
only a little above chance.

### Architecture 2: frozen embeddings + 2-layer LSTM/GRU + 2-layer ReLU classifier
**Expected test accuracy: 59%**

The RNN reads the words in order, so it can use word order and context within the story
(and therefore kind of understand what "never" refers to, or what happens before/after). But the embeddings are still static and the model
has no real commonsense knowledge. On top of that, the training set is small (about 16.8k examples) for a
2-layer RNN with far more parameters than the classifier in architecture 1, so there is a fair chance it will overfit.
So i only expect a moderate gain over architecture 1.

## Result (added 02.11.2026, after the one test run)

| | Expected test acc | Actual test acc (mean of 3 seeds) | Validation acc |
|---|---|---|---|
| Architecture 1 | 55 % | 53.1 % | 71.5 % |
| Architecture 2 | 59 % | 53.5 % | 70.1 % |

- Both are only a little above chance, as expected for Arch 1. Arch 2 did **not** gain much over Arch 1: the GRU overfits after
  3-4 epochs (train acc → 90 %+, validation loss rises), so word order did not help with frozen embeddings and 16.8k examples.
- The big gap between validation (~71 %) and test (~53 %) was not expected in this size: the test split is adversarially filtered,
  validation is not. Validation gains mostly came from surface cues (e.g. hypothesis length) that the test split removes.

## Project 2

Written on 14.12.2026, after the validation runs and before the test results of models 1 and 3
(model 2's first test seed was already evaluated, so no expectation is given for it). Metric: test accuracy.

### Model 1: RoBERTa-base config, random init, finetuned
**Expected test accuracy: 50.5%**

Without pretraining the model can only learn what the 16.8k training stories offer, and on validation that is mostly cues in
the hypotheses (validation 66%, but only ~34% on the validation examples a hypothesis-only model gets wrong). The test split was
adversarially filtered against exactly this kind of model, so I expect it to land at about chance.

### Model 3: Llama 3.1 8B Instruct, few-shot (3 examples) + option swap
**Expected test accuracy: 75%**

The LLM has some commonsense reasoning ability and never learned the dataset's shortcuts, so it should drop much less than the
finetuned models. But the test split is still adversarially filtered and even humans don't score much higher on hard ART
examples, so I only expect about 75% (validation: 93.6%).

### Result (added 14.12.2026, after the one test run)

| | Expected | Test |
|---|---|---|
| Model 1 (random init) | 50.5% | **54.4%** (± 1.5, 3 seeds) |
| Model 2 (pretrained) | – | **65.6%** (± 1.9, 3 seeds) |
| Model 3 (Llama 3.1 8B, few-shot + swap) | 75% | **83.1%** |

Both were a bit pessimistic. Model 1 is still close to chance, as expected, but slightly above it: it learned a little more than
the hypothesis cues. The LLM dropped from 93.6% (val) to 83.1%, much less than the finetuned models (model 2: 89.0% to 65.6%): the adversarial
filtering against BERT-style models hurts an LLM that never saw the training data less than I expected.
