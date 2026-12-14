"""Build the saved W&B view for the P2 submission (project sascha_ai/art-p2).

- clearer display names (BERT-small runs were the first pair; the final pair is RoBERTa-base), local_name kept in the config
- summary `submission` = 1 for the submitted models (sorts them to the top), best/val_acc also for LLM runs (one bar chart)
- view: final M1 vs M2 learning curves (2x2 acc/loss, train/val; per-epoch values, no smoothing) + smoothed per-step train loss
  + bar charts val / hard-val accuracy
Usage: python make_wandb_view.py [--view-id <nw id to overwrite>]
"""
import argparse

import wandb
import wandb_workspaces.reports.v2 as wr
import wandb_workspaces.workspaces as ws

ENTITY, PROJECT = "sascha_ai", "art-p2"

# local run name -> (display name, colour, visible in the view, submission)
RUNS = {
    "m2-roberta-base-pretrained-lr2e-5": ("M2 roberta-base pretrained seed0", "#1f4e9c", True, 1),
    "m2-roberta-base-pretrained-lr2e-5-seed1": ("M2 roberta-base pretrained seed1", "#2e6fd0", True, 1),
    "m2-roberta-base-pretrained-lr2e-5-seed2": ("M2 roberta-base pretrained seed2", "#5b9bf0", True, 1),
    "m1-roberta-base-random-lr3e-5": ("M1 roberta-base random-init seed0", "#a93226", True, 1),
    "m1-roberta-base-random-lr3e-5-seed1": ("M1 roberta-base random-init seed1", "#d35400", True, 1),
    "m1-roberta-base-random-lr3e-5-seed2": ("M1 roberta-base random-init seed2", "#e59866", True, 1),
    "m3-llama3.1-8b-few_shot3-swap-validation": ("M3 llama3.1-8b few-shot3 + swap", "#6c3483", True, 1),
    "m3-llama3.1-8b-few_shot3-swap-test": ("M3 llama3.1-8b few-shot3 + swap (test run)", "#6c3483", False, 0),
    "m1-roberta-base-random-lr1e-4": ("lr check: roberta-base random-init lr1e-4", "#7b241c", True, 0),
    "m1-roberta-base-random-lr3e-4": ("lr check: roberta-base random-init lr3e-4", "#4a235a", True, 0),
    "m1-roberta-base-random-lr1e-5": ("lr check: roberta-base random-init lr1e-5", "#1b2631", True, 0),
    "m3-llama3.1-8b-few_shot3-validation": ("llama3.1-8b few-shot3", "#8e44ad", True, 0),
    "m3-llama3.1-8b-zero_shot-swap-validation": ("llama3.1-8b zero-shot + swap", "#a569bd", True, 0),
    "m3-llama3.1-8b-zero_shot-validation": ("llama3.1-8b zero-shot", "#bb8fce", True, 0),
    "m3-llama3.1-8b-cot-validation": ("llama3.1-8b chain-of-thought", "#d2b4de", True, 0),
    "baseline-hyp-only-pretrained": ("baseline hypothesis-only (bert-small)", "#424949", True, 0),
    "baseline-rule-word-overlap": ("baseline rule word-overlap", "#7f8c8d", True, 0),
    "baseline-rule-longer": ("baseline rule longer-hypothesis", "#a6acaf", True, 0),
    "m2-pretrained-lr2e-5": ("bert-small pretrained lr2e-5", "#117a65", True, 0),
    "m1-random-lr3e-5": ("bert-small random-init lr3e-5", "#9a7d0a", True, 0),
    "m2-pretrained-lr5e-5": ("bert-small pretrained lr5e-5", "#117a65", False, 0),
    "m2-pretrained-lr1e-4": ("bert-small pretrained lr1e-4", "#117a65", False, 0),
    "m1-random-lr3e-4": ("bert-small random-init lr3e-4", "#9a7d0a", False, 0),
    "m1-random-lr1e-4": ("bert-small random-init lr1e-4", "#9a7d0a", False, 0),
    "m2-pretrained-lr2e-5-data10pct": ("bert-small pretrained 10% data", "#117a65", False, 0),
    "m2-pretrained-lr2e-5-data30pct": ("bert-small pretrained 30% data", "#117a65", False, 0),
    "m1-random-lr3e-5-data10pct": ("bert-small random-init 10% data", "#9a7d0a", False, 0),
    "m1-random-lr3e-5-data30pct": ("bert-small random-init 30% data", "#9a7d0a", False, 0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view-id")
    a = ap.parse_args()
    api = wandb.Api()
    settings = {}
    runs = list(api.runs(f"{ENTITY}/{PROJECT}"))  # materialise: api.runs() objects are cached and share one iterator
    for r in runs:
        local = r.config.get("local_name") or r.name
        if local not in RUNS:
            print("not in view:", r.name)
            continue
        name, colour, visible, sub = RUNS[local]
        r.config["local_name"] = local
        r.name = name
        if "validation/acc" in r.summary and "best/val_acc" not in r.summary:
            r.summary["best/val_acc"] = r.summary["validation/acc"]
        r.summary["submission"] = sub
        if local == "m3-llama3.1-8b-few_shot3-swap-validation":  # test accuracy of the LLM into its main run (one bar per final model)
            t = next((x for x in runs if (x.config.get("local_name") or x.name) == "m3-llama3.1-8b-few_shot3-swap-test"), None)
            if t is not None and "test/acc" in t.summary:
                r.summary["test/acc"] = t.summary["test/acc"]
        if sub and "submission" not in r.tags:
            r.tags = r.tags + ["submission"]
        r.update()
        settings[r.id] = ws.RunSettings(color=colour, disabled=not visible)

    curves = [
        wr.LinePlot(title="Validation accuracy", x="epoch", y=["val/acc"], smoothing_type="none", layout=wr.Layout(w=12, h=8)),
        wr.LinePlot(title="Validation loss", x="epoch", y=["val/loss"], smoothing_type="none", layout=wr.Layout(x=12, w=12, h=8)),
        wr.LinePlot(title="Train accuracy", x="epoch", y=["train/acc"], smoothing_type="none", layout=wr.Layout(y=8, w=12, h=8)),
        wr.LinePlot(title="Train loss", x="epoch", y=["train/loss"], smoothing_type="none", layout=wr.Layout(x=12, y=8, w=12, h=8)),
        # per-step training loss is noisy (batch 32): exponential smoothing, original faint in the background
        wr.LinePlot(title="Train loss per step (smoothed)", x="Step", y=["train/loss_step"], smoothing_type="exponential",
                    smoothing_factor=0.9, smoothing_show_original=True, layout=wr.Layout(y=16, w=24, h=8)),
    ]
    bars = [
        wr.BarPlot(title="TEST accuracy (final models, evaluated once, n=1532)", metrics=["test/acc"],
                   range_x=(0.4, 1.0), layout=wr.Layout(w=24, h=8)),
        wr.BarPlot(title="Validation accuracy (best epoch; LLM n=500)", metrics=["best/val_acc"],
                   range_x=(0.4, 1.0), layout=wr.Layout(y=8, w=12, h=10)),
        wr.BarPlot(title="Hard-val accuracy (284 val examples the hypothesis-only model gets wrong)",
                   metrics=["hard_val/acc"], range_x=(0.0, 1.0), layout=wr.Layout(x=12, y=8, w=12, h=10)),
    ]
    view = ws.Workspace(
        entity=ENTITY, project=PROJECT, name="P2 submission: M1 random-init vs M2 pretrained vs M3 LLM",
        sections=[
            ws.Section(name="Accuracy: all models and baselines", panels=bars, is_open=True),
            ws.Section(name="Learning curves (M1 vs M2 roberta-base, 3 seeds; bert-small pair for size)", panels=curves,
                       is_open=True),
        ],
        runset_settings=ws.RunsetSettings(
            order=[ws.Ordering(ws.Summary("submission"), ascending=False),
                   ws.Ordering(ws.Summary("best/val_acc"), ascending=False)],
            run_settings=settings,
            pinned_columns=["run:displayName", "summary:test/acc", "summary:best/val_acc", "summary:hard_val/acc", "summary:best/epoch"],
        ),
    )
    if a.view_id:
        old = ws.Workspace.from_url(f"https://forge.coreweave.com/{ENTITY}/{PROJECT}?nw={a.view_id}")
        view._internal_name = old._internal_name
        view._internal_id = old._internal_id
        view.save()
    else:
        view.save()
    print(view.url)


if __name__ == "__main__":
    main()
