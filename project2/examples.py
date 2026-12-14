"""Pick validation examples for the slides: model 2 (RoBERTa-base pretrained, seed 0) wrong, Llama few-shot3 + swap right,
and the hypothesis-only baseline wrong (hard val). Also the reverse case (M2 right, Llama wrong)."""
import json, pathlib, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent
df = pd.read_parquet(HERE.parent.parent / "data" / "validation.parquet")
y = df["label"].astype(int).to_numpy() - 1
def ft(run): return [int(p > 0.5) for p in json.loads((HERE / "runs" / run / "val_predictions.json").read_text())]
m2, m1, hyp = ft("m2-roberta-base-pretrained-lr2e-5"), ft("m1-roberta-base-random-lr3e-5"), ft("baseline-hyp-only-pretrained")
idx = {(r.observation_1, r.hypothesis_1, r.hypothesis_2): i for i, r in enumerate(df.itertuples())}
llm = {idx[(r["o1"], r["h1"], r["h2"])]: r["pred"] - 1 for r in json.loads((HERE / "runs/m3-llama3.1-8b-few_shot3-swap-validation/predictions.json").read_text())}
def show(i):
    r = df.iloc[i]
    print(f"#{i} gold=h{y[i]+1} | M1 h{m1[i]+1} M2 h{m2[i]+1} LLM h{llm[i]+1} hyp-only h{hyp[i]+1}")
    print("  O1:", r.observation_1); print("  h1:", r.hypothesis_1); print("  h2:", r.hypothesis_2); print("  O2:", r.observation_2)
both = [i for i in llm if m2[i] != y[i] and llm[i] == y[i] and hyp[i] != y[i]]
rev = [i for i in llm if m2[i] == y[i] and llm[i] != y[i]]
allw = [i for i in llm if m2[i] != y[i] and llm[i] != y[i]]
print(f"LLM sample n={len(llm)}: M2 wrong & LLM right & hyp-only wrong: {len(both)}; M2 right & LLM wrong: {len(rev)}; both wrong: {len(allw)}\n")
print("== M2 wrong, LLM right (hard)"); [show(i) for i in both[:8]]
print("\n== M2 right, LLM wrong"); [show(i) for i in rev[:4]]
print("\n== both wrong"); [show(i) for i in allw[:4]]
