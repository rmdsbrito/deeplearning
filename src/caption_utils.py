import matplotlib.pyplot as plt
from utils import plot_band
import os
import json
import torch


def plot_caption_curves(histories, save_path):
    fig, (ax_loss, ax_ppl) = plt.subplots(1, 2, figsize=(11, 4))

    # Loss (training and validation)
    plot_band(ax_loss, [h["train_loss"] for h in histories], "tab:blue", "Cross-Entropy Loss", label="Train")
    plot_band(ax_loss, [h["val_loss"] for h in histories], "tab:orange", "Cross-Entropy Loss", label="Validation")
    ax_loss.set_title("Loss Curves")

    # Perplexity (training and validation)
    plot_band(ax_ppl, [h["train_ppl"] for h in histories], "tab:blue", "Perplexity", label="Train")
    plot_band(ax_ppl, [h["val_ppl"] for h in histories], "tab:orange", "Perplexity", label="Validation")
    ax_ppl.set_title("Perplexity Curves")

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_run_results(key, cfg, histories, all_test_metrics, examples_text, out_dir="results"):
    exp_dir = os.path.join(out_dir, key)
    os.makedirs(exp_dir, exist_ok=True)

    # Q3.3 - MEAN and STD between seeds
    summary = {}
    for metric in ["perplexity", "bleu4", "class_mention", "distinct_1", "distinct_2"]:
        vals = torch.tensor([m[metric] for m in all_test_metrics], dtype=torch.float)
        summary[metric] = {
            "mean": round(vals.mean().item(), 4),
            "std": round(vals.std(unbiased=False).item(), 4) if len(vals) > 1 else 0.0,
        }

    # Cleans the hypotheses so the file remains clean
    clean_metrics = [{k: v for k, v in m.items() if k != "hypotheses"} for m in all_test_metrics]
    payload = {
        "name": cfg["name"],
        "epochs": cfg["epochs"],
        "patience": cfg["patience"],
        "seeds": list(cfg["seeds"]),
        "num_parameters": all_test_metrics[0]["num_parameters"],
        "summary_mean_std": summary,
        "per_seed_metrics": clean_metrics,
        "histories": histories,
    }
    with open(os.path.join(exp_dir, "results.json"), "w") as f:
        json.dump(payload, f, indent=2)

    with open(os.path.join(exp_dir, "examples.txt"), "w") as f:
        f.write(examples_text)

    plot_caption_curves(histories, os.path.join(exp_dir, "curves.png"))
    print(f"Resultados guardados em: {exp_dir}/")