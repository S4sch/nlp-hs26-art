"""Rule baselines for ART (no learning): reference points for what surface cues alone can do.

    word_overlap: pick the hypothesis that shares more content words (lowercased, no stopwords) with o1 + o2
    longer:       pick the longer hypothesis (the length cue from P1)
Ties go to hypothesis 1. Logged to W&B (group "baselines") with val/acc.

Usage: python rule_baselines.py [--split validation] [--wandb online]
"""
import argparse, json, pathlib, re

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data"
STOP = set("""a an the and or but if of at by for with about to from in on off up down out over under again then once here there when where why
how all any both each few more most other some such no nor not only own same so than too very can will just is are was were be been being have
has had having do does did doing i me my we our you your he him his she her it its they them their this that these those what which who whom
as until while into through during before after above below s t don should now""".split())


def words(s):
    return {w for w in re.findall(r"[a-z0-9']+", s.lower()) if w not in STOP}


def predict(r, rule):
    if rule == "word_overlap":
        ctx = words(r.observation_1) | words(r.observation_2)
        a, b = len(words(r.hypothesis_1) & ctx), len(words(r.hypothesis_2) & ctx)
    else:
        a, b = len(r.hypothesis_1.split()), len(r.hypothesis_2.split())
    return 2 if b > a else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="validation")
    p.add_argument("--wandb", default="online", choices=["offline", "online", "disabled"])
    a = p.parse_args()
    df = pd.read_parquet(DATA / f"{a.split}.parquet")
    import wandb
    for rule in ("word_overlap", "longer"):
        preds = [predict(r, rule) for r in df.itertuples()]
        acc = sum(int(p == l) for p, l in zip(preds, df.label)) / len(df)
        out = HERE / "runs" / f"baseline-rule-{rule}-{a.split}"
        out.mkdir(parents=True, exist_ok=True)
        json.dump({f"{a.split}/acc": acc, "n": len(df)}, open(out / "result.json", "w"))
        run = wandb.init(project="art-p2", entity="sascha_ai", name=f"baseline-rule-{rule.replace('_', '-')}", group="baselines",
                         dir=str(out), mode=a.wandb, config={"rule": rule, "split": a.split}, tags=["rule", "baseline"])
        run.summary.update({"best/val_acc" if a.split == "validation" else f"{a.split}/acc": acc})
        run.finish()
        print(rule, round(acc, 4))


if __name__ == "__main__":
    main()
