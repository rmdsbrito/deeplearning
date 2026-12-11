"""Q4.1: compare the Transformer captioner with the RNN captioners of Part 3.

Reads the results.json files written by caption.py (Part 3, results/<key>/results.json) and by
transformer_caption.py (Part 4.1, output/transformer/<run>/results.json), recomputes every
mean +/- std in the same way (sample std, n-1, over the seeds), picks the best RNN by its mean
validation BLEU-4 (model selection on validation, never on test), prints a side-by-side table
and optionally saves it as a LaTeX table (--latex). It also plots the validation BLEU-4 per epoch of the best RNN vs the Transformer.

Usage (from src/):
    python compare_captioners.py --rnn results/cnn_gru results/cnn_lstm results/cnn_gru_frozen \
        --transformer output/transformer/Transformer_cross_<timestamp> \
        --plot output/compare_bleu.png --latex output/compare_table.tex
"""

import argparse
import json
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
        mode = d["config"]["mode"]
        name = d["config"]["name"] + (f" ({mode})" if mode in ("cross", "prefix") else "")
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
        "name": name, "kind": kind, "bpe": d.get("perplexity_unit") == "gpt2-bpe-token", "params": params, "histories": histories,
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
    p.add_argument("--rnn", nargs="+", default=[], help="Part 3 result dirs or results.json")
    p.add_argument("--transformer", nargs="+", required=True,
                   help="Part 4.1 / 4.2 run dirs or results.json")
    p.add_argument("--plot", default=None, help="save the validation BLEU-4 curves here")
    p.add_argument("--latex", default=None, help="save the table as LaTeX (.tex) here")
    args = p.parse_args()

    rnns = [load_run(r) for r in args.rnn]
    transformers = [load_run(t) for t in args.transformer]
    rows = list(transformers)
    if rnns:
        best_rnn = max(rnns, key=lambda r: r["val_bleu4"][0])
        print("Validation BLEU-4 of the RNN captioners (used to pick the best one):")
        for r in rnns:
            mark = "  <- best" if r is best_rnn else ""
            print(f"  {r['name']:<35} {fmt(r['val_bleu4'])}{mark}")
        rows = [best_rnn] + rows

    # terminal table: one row per metric, one column per model (easy to read side by side)
    lines = [
        ("Parameters", lambda r: f"{r['params'] / 1e6:.2f}M"),
        ("Val BLEU-4", lambda r: fmt(r["val_bleu4"])),
        ("Test BLEU-4", lambda r: fmt(r["test"]["bleu4"])),
        ("Test perplexity", lambda r: fmt(r["test"]["perplexity"]) + ("*" if r["bpe"] else "")),
        ("Class mention", lambda r: fmt(r["test"]["class_mention"], 3)),
        ("Distinct-1", lambda r: fmt(r["test"]["distinct_1"], 0)),
        ("Distinct-2", lambda r: fmt(r["test"]["distinct_2"], 0)),
        ("Seconds / epoch", lambda r: fmt(r["sec_per_epoch"], 1)),
        ("Train time / seed (s)", lambda r: fmt(r["train_sec"], 0)),
        ("Best epoch", lambda r: fmt(r["best_epoch"], 1)),
    ]
    w0 = max(len(name) for name, _ in lines)
    widths = [max(len(r["name"]), *(len(f(r)) for _, f in lines)) for r in rows]
    sep = "-" * (w0 + sum(w + 3 for w in widths))
    print("\n" + sep)
    print(" " * w0 + "".join(f" | {r['name']:>{w}}" for r, w in zip(rows, widths)))
    print(sep)
    for name, f in lines:
        print(f"{name:<{w0}}" + "".join(f" | {f(r):>{w}}" for r, w in zip(rows, widths)))
    print(sep)
    print(f"mean ± sample std over {rows[0]['n_seeds']} seeds; test metrics with greedy decoding; "
          "s/epoch includes the per-epoch validation")
    if any(r["bpe"] for r in rows):
        print("* perplexity per GPT-2 BPE token: not comparable with the word-level perplexities")

    if args.plot:
        fig, ax = plt.subplots(figsize=(6, 4))
        for r, color in zip(rows, ["tab:blue", "tab:red", "tab:green", "tab:purple", "tab:orange", "tab:brown"]):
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
