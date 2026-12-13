"""NLP HS26 Project 2, model 3: an 8B LLM (Llama 3.1 8B Instruct, Q8_0 GGUF) on ART by prompting only (no training).

The model runs locally in llama.cpp's llama-server (OpenAI-compatible API). Greedy decoding (temperature 0).

Prompt variants (--variant):
    zero_shot   task description + the example; the answer is read from the logprobs of the tokens "1" and "2"
    few_shot    the same, with k solved training examples as earlier chat turns (fixed, seed 0)
    cot         "think step by step" first, then a last line "Answer: 1|2" (parsed; unparsable counts as wrong)
    --swap      also ask with the two hypotheses swapped and average the two probabilities (removes position bias)

Usage:
    python llm_prompt.py --variant zero_shot --split validation --limit 500
    python llm_prompt.py --variant few_shot --k 3 --swap --split test        # final choice only, once
"""
import argparse, json, math, pathlib, random, re, time, urllib.request

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data"

SYSTEM = ("You solve abductive commonsense reasoning tasks. You get the beginning and the end of a short story and two "
          "possible middle parts. Pick the middle part that most plausibly explains how the story gets from the beginning to the end.")


def user_msg(o1, o2, h1, h2, cot=False):
    tail = ("Think step by step in at most 3 short sentences, then write the last line as 'Answer: 1' or 'Answer: 2'."
            if cot else "Answer with the number only: 1 or 2.")
    return f"Beginning: {o1}\nEnd: {o2}\nOption 1: {h1}\nOption 2: {h2}\n{tail}"


def chat(url, messages, max_tokens, logprobs):
    body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens, "cache_prompt": True}
    if logprobs:
        body.update({"logprobs": True, "top_logprobs": 20})
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())


def p_second(resp):
    """P(option 2) from the first answer token's top logprobs (renormalised over '1' and '2')."""
    top = resp["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    lp = {"1": -1e9, "2": -1e9}
    for t in top:
        k = t["token"].strip()
        if k in lp:
            lp[k] = max(lp[k], t["logprob"])
    a, b = math.exp(lp["1"]), math.exp(lp["2"])
    return 0.5 if a + b == 0 else b / (a + b)


def ask(a, shots, o1, o2, h1, h2):
    msgs = [{"role": "system", "content": SYSTEM}] + shots + [{"role": "user", "content": user_msg(o1, o2, h1, h2, a.variant == "cot")}]
    if a.variant == "cot":
        r = chat(a.url, msgs, 200, False)
        text = r["choices"][0]["message"]["content"]
        m = re.findall(r"Answer:\s*([12])", text)
        return (None if not m else float(m[-1] == "2")), text
    r = chat(a.url, msgs, 1, True)
    return p_second(r), r["choices"][0]["message"]["content"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["zero_shot", "few_shot", "cot"], default="zero_shot")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--swap", action="store_true")
    p.add_argument("--split", default="validation")
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--url", default="http://127.0.0.1:18791")
    p.add_argument("--name", default=None)
    p.add_argument("--wandb", default="offline", choices=["offline", "online", "disabled"])
    a = p.parse_args()
    a.name = a.name or f"m3-llama3.1-8b-{a.variant}{a.k if a.variant == 'few_shot' else ''}{'-swap' if a.swap else ''}-{a.split}"
    df = pd.read_parquet(DATA / f"{a.split}.parquet")
    if a.limit and a.limit < len(df):
        df = df.sample(n=a.limit, random_state=0)  # same subset for every variant
    shots = []
    if a.variant == "few_shot":
        tr = pd.read_parquet(DATA / "train.parquet").sample(n=a.k, random_state=0)
        for _, r in tr.iterrows():
            shots += [{"role": "user", "content": user_msg(r.observation_1, r.observation_2, r.hypothesis_1, r.hypothesis_2)},
                      {"role": "assistant", "content": str(int(r.label))}]
    out = HERE / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    import wandb
    run = wandb.init(project="art-p2", entity="sascha_ai", name=a.name, group="model3-llm", dir=str(out), mode=a.wandb,
                     config={**vars(a), "model": "Llama-3.1-8B-Instruct Q8_0 (llama.cpp)", "n": len(df), "system": SYSTEM},
                     tags=["llm", a.variant])
    correct = unparsed = 0
    rows, t0 = [], time.time()
    for i, (_, r) in enumerate(df.iterrows(), 1):
        p2, raw = ask(a, shots, r.observation_1, r.observation_2, r.hypothesis_1, r.hypothesis_2)
        if a.swap:
            q1, raw2 = ask(a, shots, r.observation_1, r.observation_2, r.hypothesis_2, r.hypothesis_1)  # here "1" means h2
            if p2 is not None and q1 is not None:
                p2 = (p2 + (1 - q1)) / 2
            raw = [raw, raw2]
        if p2 is None:
            unparsed += 1
            pred = None
        else:
            pred = 2 if p2 > 0.5 else 1
        correct += int(pred == int(r.label))
        rows.append({"o1": r.observation_1, "o2": r.observation_2, "h1": r.hypothesis_1, "h2": r.hypothesis_2,
                     "label": int(r.label), "pred": pred, "p2": p2, "raw": raw})
        if i % 25 == 0:
            wandb.log({"progress/acc": correct / i, "progress/n": i}, step=i)
            print(f"{i}/{len(df)} acc={correct / i:.3f} unparsed={unparsed} {(time.time() - t0) / i:.1f}s/ex", flush=True)
    acc = correct / len(df)
    pred2 = sum(x["pred"] == 2 for x in rows) / len(rows)
    res = {f"{a.split}/acc": acc, "n": len(df), "unparsed": unparsed, "share_pred_option2": pred2, "minutes": (time.time() - t0) / 60}
    run.summary.update(res)
    run.log({"predictions": wandb.Table(dataframe=pd.DataFrame(rows).astype({"raw": str}))})
    json.dump(res, open(out / "result.json", "w"), indent=2)
    json.dump(rows, open(out / "predictions.json", "w"), indent=1)
    print(json.dumps(res))
    run.finish()


if __name__ == "__main__":
    main()
