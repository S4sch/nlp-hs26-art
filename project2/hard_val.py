"""'Hard val': the validation examples the hypothesis-only baseline gets wrong.

The ART test split was adversarially filtered (wrong hypotheses picked to fool simple models), so validation accuracy mostly
measures how well a model uses cues in the hypotheses. The examples the hypothesis-only model (sees only h, no O1/O2) gets
wrong are a stand-in for the test split without touching it.

Usage:
    python hard_val.py                 # print val + hard-val accuracy of every run in runs/
    python hard_val.py --wandb         # also write hard_val/acc into the W&B summary of each run (project sascha_ai/art-p2)
"""
import argparse, json, pathlib

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data"
BASELINE = HERE / "runs" / "baseline-hyp-only-pretrained"


def gold(df):
    lab = df["label"].astype(int).to_numpy()
    return lab - lab.min() if lab.min() == 1 else lab  # -> 0 = h1, 1 = h2


def preds(run, df):
    """-> dict {validation index: correct (bool)}, or None."""
    y = gold(df)
    p = run / "val_predictions.json"
    if p.exists():  # finetuned models: P(h2) per validation example, in order
        return {i: int(x > 0.5) == y[i] for i, x in enumerate(json.loads(p.read_text()))}
    p = run / "predictions.json"
    if p.exists():  # LLM: a sample of validation examples with o1/h1/h2, label and pred (1 = h1, 2 = h2)
        idx = {(r.observation_1, r.hypothesis_1, r.hypothesis_2): i for i, r in enumerate(df.itertuples())}
        return {idx[(r["o1"], r["h1"], r["h2"])]: r["pred"] == r["label"] for r in json.loads(p.read_text())}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()
    df = pd.read_parquet(DATA / "validation.parquet")
    base = preds(BASELINE, df)
    hard = {i for i, ok in base.items() if not ok}
    print(f"hard val: {len(hard)} of {len(df)} examples")
    out = {}
    for run in sorted((HERE / "runs").iterdir()):
        if run.name.endswith("-test"):  # LLM test run: predictions on the test split, not validation
            continue
        p = preds(run, df)
        if p is None:
            continue
        n = len(p)
        acc = sum(p.values()) / n
        h = [i for i in p if i in hard]
        hacc = sum(p[i] for i in h) / len(h)
        out[run.name] = {"val_acc": acc, "hard_val_acc": hacc, "n": n, "n_hard": len(h)}
        print(f"{run.name:48s} val {100*acc:5.1f}  hard {100*hacc:5.1f}  (n={n}, hard n={len(h)})")
    (HERE / "hard_val.json").write_text(json.dumps(out, indent=1))
    if a.wandb:
        import wandb
        api = wandb.Api()
        for r in api.runs("sascha_ai/art-p2"):
            v = out.get(r.config.get("local_name") or r.name)
            if v:
                r.summary["hard_val/acc"] = v["hard_val_acc"]
                r.summary.update()


if __name__ == "__main__":
    main()
