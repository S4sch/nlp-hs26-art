"""NLP HS26 Project 2: finetune a Transformer on ART (abductive commonsense reasoning) as a 2-way multiple-choice task.

Models 1 and 2 share one architecture (same config): only the weights differ.
    --init pretrained   model 2: pretrained weights of --base (BERT-small by default; not trained on ART)
    --init random       model 1: the same config, randomly initialised

Input format (one sequence per hypothesis, story order, BERT segments):
    story:    [CLS] o1 [SEP] h o2 [SEP]       (segment 0 = beginning, segment 1 = hypothesis + ending)
    hyp_only: [CLS] h [SEP]                   (baseline: how far do the hypotheses alone get?)
Each sequence gets one score from the multiple-choice head; softmax over the 2 scores; cross-entropy with the gold choice.

Preprocessing: only the model's own WordPiece tokenizer (uncased model -> lowercasing is part of it). No stopword removal,
no stemming: the pretrained model was trained on full text. Truncation at --max_len (ART stories are short; the script
prints how many sequences would be cut).

Usage:
    python train_mc.py --init pretrained --name bert-small-pretrained-lr5e-5
    python train_mc.py --init random --lr 1e-4 --name bert-small-random-lr1e-4
    python train_mc.py --run runs/<name> --test          # evaluate the best checkpoint of a finished run on the test split (once!)
"""
import argparse, json, math, os, pathlib, random, time

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForMultipleChoice, AutoTokenizer, get_linear_schedule_with_warmup

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data"  # train/validation/test.parquet of amarfurt/art-nlp-hs26


def load(split, fraction=1.0, seed=0):
    df = pd.read_parquet(DATA / f"{split}.parquet")
    if fraction < 1.0:
        df = df.sample(frac=fraction, random_state=seed)
    return df.reset_index(drop=True)


def encode(tok, df, fmt, max_len):
    """-> input_ids / token_type_ids / attention_mask of shape [n, 2, max_len], labels [n] (0 = h1 is plausible)."""
    firsts, seconds = [], []
    for _, r in df.iterrows():
        for h in (r["hypothesis_1"], r["hypothesis_2"]):
            if fmt == "story":
                firsts.append(r["observation_1"]); seconds.append(f"{h} {r['observation_2']}")
            elif fmt == "hyp_only":
                firsts.append(h); seconds.append(None)
            else:
                raise ValueError(fmt)
    if fmt == "hyp_only":
        full = tok(firsts)
        enc = tok(firsts, truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    else:
        full = tok(firsts, seconds)
        enc = tok(firsts, seconds, truncation="only_second", max_length=max_len, padding="max_length", return_tensors="pt")
    lengths = [len(x) for x in full["input_ids"]]
    cut = sum(l > max_len for l in lengths)
    stats = {"max_tokens": max(lengths), "mean_tokens": sum(lengths) / len(lengths), "truncated": cut}
    out = {k: v.view(len(df), 2, -1) for k, v in enc.items()}
    out["labels"] = torch.tensor(df["label"].astype(int).values - 1)
    return out, stats


def batches(data, idx, bs):
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        # trim padding to the longest sequence in the batch (faster on CPU)
        L = int(data["attention_mask"][b].sum(-1).max())
        yield {k: (v[b][..., :L] if v.dim() == 3 else v[b]) for k, v in data.items()}


@torch.no_grad()
def evaluate(model, data, bs=128):
    model.eval()
    losses, correct, preds = 0.0, 0, []
    idx = list(range(len(data["labels"])))
    for b in batches(data, idx, bs):
        out = model(**b)
        losses += out.loss.item() * len(b["labels"])
        p = out.logits.argmax(-1)
        correct += (p == b["labels"]).sum().item()
        preds += out.logits.softmax(-1)[:, 1].tolist()
    n = len(idx)
    return losses / n, correct / n, preds


def train(a):
    torch.manual_seed(a.seed); random.seed(a.seed)
    torch.set_num_threads(a.threads)
    out = HERE / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.base)
    if a.init == "pretrained":
        model = AutoModelForMultipleChoice.from_pretrained(a.base)
    else:
        model = AutoModelForMultipleChoice.from_config(AutoConfig.from_pretrained(a.base))
    tr, stats = encode(tok, load("train", a.train_fraction, a.seed), a.format, a.max_len)
    va, _ = encode(tok, load("validation"), a.format, a.max_len)
    cfg = {**vars(a), "train_examples": len(tr["labels"]), "params": sum(p.numel() for p in model.parameters()),
           "token_stats_train": stats, "arch": {k: getattr(model.config, k) for k in ("num_hidden_layers", "hidden_size", "num_attention_heads", "intermediate_size")}}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps(cfg, indent=2), flush=True)

    import wandb
    run = wandb.init(project=a.project, entity=a.entity, name=a.name, config=cfg, dir=str(out), mode=a.wandb,
                     group=a.group or None, tags=[a.init, a.format])

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(tr["labels"]) / a.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps_per_epoch * a.epochs), steps_per_epoch * a.epochs)
    best, bad, step, t0 = float("inf"), 0, 0, time.time()
    metrics = open(out / "metrics.jsonl", "w")
    for epoch in range(1, a.epochs + 1):
        model.train()
        idx = list(range(len(tr["labels"]))); random.shuffle(idx)
        run_loss = run_corr = run_n = 0
        for b in batches(tr, idx, a.batch):
            o = model(**b)
            opt.zero_grad(); o.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            n = len(b["labels"])
            run_loss += o.loss.item() * n; run_corr += (o.logits.argmax(-1) == b["labels"]).sum().item(); run_n += n
            if step % a.log_every == 0:
                wandb.log({"train/loss_step": o.loss.item(), "lr": sched.get_last_lr()[0]}, step=step)
        vl, vacc, vpred = evaluate(model, va)
        row = {"epoch": epoch, "train/loss": run_loss / run_n, "train/acc": run_corr / run_n, "val/loss": vl, "val/acc": vacc,
               "minutes": (time.time() - t0) / 60}
        wandb.log(row, step=step)
        metrics.write(json.dumps(row) + "\n"); metrics.flush()
        print(json.dumps(row), flush=True)
        if vl < best:
            best, bad = vl, 0
            torch.save(model.state_dict(), out / "best.pt")
            json.dump({"epoch": epoch, "val/loss": vl, "val/acc": vacc}, open(out / "result.json", "w"))
            json.dump(vpred, open(out / "val_predictions.json", "w"))
            run.summary.update({"best/val_loss": vl, "best/val_acc": vacc, "best/epoch": epoch})
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop after epoch {epoch}", flush=True)
                break
    run.finish()


def test(a):
    """Evaluate the best checkpoint of a finished run on the test split and store result_test.json."""
    out = pathlib.Path(a.run)
    cfg = json.loads((out / "config.json").read_text())
    torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained(cfg["base"])
    model = AutoModelForMultipleChoice.from_config(AutoConfig.from_pretrained(cfg["base"]))
    model.load_state_dict(torch.load(out / "best.pt"))
    te, _ = encode(tok, load("test"), cfg["format"], cfg["max_len"])
    loss, acc, preds = evaluate(model, te)
    res = {"test/loss": loss, "test/acc": acc, "n": len(preds)}
    json.dump(res, open(out / "result_test.json", "w")); json.dump(preds, open(out / "test_predictions.json", "w"))
    print(json.dumps(res))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--init", choices=["pretrained", "random"], default="pretrained")
    p.add_argument("--base", default="google/bert_uncased_L-4_H-512_A-8")
    p.add_argument("--format", choices=["story", "hyp_only"], default="story")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--max_len", type=int, default=96)
    p.add_argument("--train_fraction", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--name", default=None)
    p.add_argument("--group", default="")
    p.add_argument("--project", default="art-p2")
    p.add_argument("--entity", default="sascha_ai")
    p.add_argument("--wandb", default="offline", choices=["offline", "online", "disabled"])
    p.add_argument("--run", help="with --test: run directory to evaluate")
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    if a.test:
        test(a)
    else:
        a.name = a.name or f"{a.init}-{a.format}-lr{a.lr:g}"
        train(a)
