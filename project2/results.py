"""Final results table: train / val / hard-val / test accuracy of the submitted models (mean ± std over seeds).
Train and val accuracy are taken at the best epoch (lowest validation loss = the checkpoint that was tested)."""
import json, pathlib, statistics as st
HERE = pathlib.Path(__file__).resolve().parent
R = HERE / "runs"
hv = json.loads((HERE / "hard_val.json").read_text())

def ft(run):
    rows = [json.loads(l) for l in (R / run / "metrics.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if "val/loss" in r]
    best = min(rows, key=lambda r: r["val/loss"])
    return {"train": best["train/acc"], "val": best["val/acc"], "hard": hv[run]["hard_val_acc"],
            "test": json.loads((R / run / "result_test.json").read_text())["test/acc"]}

def fmt(xs):
    xs = [100 * x for x in xs]
    return f"{st.mean(xs):.1f} ± {st.stdev(xs):.1f}" if len(xs) > 1 else f"{xs[0]:.1f}"

out = {}
for label, base in [("M1 RoBERTa-base random init (lr 3e-5)", "m1-roberta-base-random-lr3e-5"),
                    ("M2 RoBERTa-base pretrained (lr 2e-5)", "m2-roberta-base-pretrained-lr2e-5")]:
    rs = [ft(base + s) for s in ("", "-seed1", "-seed2")]
    out[label] = {k: fmt([r[k] for r in rs]) for k in ("train", "val", "hard", "test")}
llm_val = json.loads((R / "m3-llama3.1-8b-few_shot3-swap-validation/result.json").read_text())["validation/acc"]
llm_test = json.loads((R / "m3-llama3.1-8b-few_shot3-swap-test/result.json").read_text())["test/acc"]
out["M3 Llama 3.1 8B few-shot 3 + swap"] = {"train": "–", "val": fmt([llm_val]),
    "hard": fmt([hv["m3-llama3.1-8b-few_shot3-swap-validation"]["hard_val_acc"]]), "test": fmt([llm_test])}
print("| Model | Train | Val | Hard val | Test |\n|---|---|---|---|---|")
for k, v in out.items():
    print(f"| {k} | {v['train']} | {v['val']} | {v['hard']} | **{v['test']}** |")
(HERE / "results.json").write_text(json.dumps(out, indent=1))
