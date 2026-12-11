"""Q4.1: compare the Transformer captioner with the RNN captioners of Part 3.

Reads the results.json files written by caption.py (Part 3, results/<key>/results.json) and by
transformer_caption.py (Part 4.1, output/transformer/<run>/results.json), recomputes every
mean +/- std in the same way (sample std, n-1, over the seeds), picks the best RNN by its mean
validation BLEU-4 (model selection on validation, never on test), and prints a Markdown and a
LaTeX table. It also plots the validation BLEU-4 per epoch of the best RNN vs the Transformer.

Usage (from src/):
    python compare_captioners.py --rnn results/cnn_gru results/cnn_lstm results/cnn_gru_frozen \
        --transformer output/transformer/Transformer_cross_<timestamp> \
        --plot output/compare_bleu.png
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

METRICS = ["bleu4", "perplexity", "class_mention", "distinct_1", "distinct_2"]


def mean_std(values):
    t = torch.tensor(values, dtype=torch.float64)
    return t.mean().item(), (t.std(unbiased=True).item() if len(t) > 1 else 0.0)


def load_run(path):
    """Return a common dict for a results.json of either script."""
    path = Path(path)
    if path.is_dir():
        path = path / "results.json"
    d = json.loads(path.read_text())
    if "runs" in d:                                  # transformer_caption.py
        histories = [r["history"] for r in d["runs"]]
        tests = [r["test"] for r in d["runs"]]
        name = f"{d['config']['name']} ({d['config']['mode']})"
        params = d["trainable_parameters"]
        kind = "transformer"
    else:                                            # caption.py (Part 3)
        histories = d["histories"]
        tests = d["per_seed_metrics"]
        name = d["name"]
        params = d["num_parameters"]
        kind = "rnn"
    best_val = [h["val_score"][h["best_epoch"] - 1] for h in histories]
    return {
        "name": name, "kind": kind, "params": params, "histories": histories,
        "val_bleu4": mean_std(best_val),
        "test": {m: mean_std([t[m] for t in tests]) for m in METRICS},
        "sec_per_epoch": mean_std([sum(h["seconds"]) / len(h["seconds"]) for h in histories]),
        "train_sec": mean_std([sum(h["seconds"]) for h in histories]),
        "best_epoch": mean_std([h["best_epoch"] for h in histories]),
        "n_seeds": len(histories),
    }


def fmt(ms, digits=2):
    return f"{ms[0]:.{digits}f} ± {ms[1]:.{digits}f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rnn", nargs="+", required=True, help="Part 3 result dirs or results.json")
    p.add_argument("--transformer", nargs="+", required=True, help="Part 4.1 run dirs")
    p.add_argument("--plot", default=None, help="save the validation BLEU-4 curves here")
    args = p.parse_args()

    rnns = [load_run(r) for r in args.rnn]
    transformers = [load_run(t) for t in args.transformer]
    best_rnn = max(rnns, key=lambda r: r["val_bleu4"][0])
    print("Validation BLEU-4 of the RNN captioners (used to pick the best one):")
    for r in rnns:
        mark = "  <- best" if r is best_rnn else ""
        print(f"  {r['name']:<35} {fmt(r['val_bleu4'])}{mark}")

    rows = [best_rnn] + transformers
    header = ["Model", "Params", "Val BLEU-4", "Test BLEU-4", "PPL", "Class mention",
              "Distinct-1", "Distinct-2", "s/epoch", "Train time (s)", "Best epoch"]
    print("\n| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        t = r["test"]
        cells = [r["name"], f"{r['params'] / 1e6:.2f}M", fmt(r["val_bleu4"]), fmt(t["bleu4"]),
                 fmt(t["perplexity"]), fmt(t["class_mention"], 3), fmt(t["distinct_1"], 0),
                 fmt(t["distinct_2"], 0), fmt(r["sec_per_epoch"], 1), fmt(r["train_sec"], 0),
                 fmt(r["best_epoch"], 1)]
        print("| " + " | ".join(cells) + " |")

    print("\n% LaTeX")
    print(r"\begin{tabular}{lrrrrrrr}")
    print(r"\toprule")
    print(r"Model & Params & BLEU-4 & PPL & Class mention & Dist-1 / Dist-2 & s/epoch & Train time (s) \\")
    print(r"\midrule")
    for r in rows:
        t = r["test"]
        pm = lambda ms, d=2: f"${ms[0]:.{d}f} \\pm {ms[1]:.{d}f}$"
        print(f"{r['name']} & {r['params'] / 1e6:.2f}M & {pm(t['bleu4'])} & {pm(t['perplexity'])} & "
              f"{pm(t['class_mention'], 3)} & {t['distinct_1'][0]:.0f} / {t['distinct_2'][0]:.0f} & "
              f"{r['sec_per_epoch'][0]:.1f} & {pm(r['train_sec'], 0)} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(f"\n(mean ± sample std over {rows[0]['n_seeds']} seeds; test metrics with greedy decoding; "
          "s/epoch includes the per-epoch validation)")

    if args.plot:
        fig, ax = plt.subplots(figsize=(6, 4))
        for r, color in zip(rows, ["tab:blue", "tab:red", "tab:green", "tab:purple"]):
            for i, h in enumerate(r["histories"]):
                ax.plot(range(1, len(h["val_score"]) + 1), h["val_score"], color=color,
                        alpha=1.0 if i == 0 else 0.35, label=r["name"] if i == 0 else None)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation BLEU-4 (greedy)")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=200, bbox_inches="tight")
        print(f"Saved {args.plot}")


if __name__ == "__main__":
    main()
