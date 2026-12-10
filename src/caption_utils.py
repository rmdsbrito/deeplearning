import matplotlib.pyplot as plt
from utils import plot_band
import os
import json
import re
import time
import torch
import torch.nn.functional as F
from classify import EXPERIMENTS, load_classification_data
from train import train, set_seed
from load_data import load_coco_dominant10
from metrics import bleu4, class_mention_accuracy, distinct_ngrams
from vocab import tokenize



def plot_examples_grid(key, out_dir="results", cols=2):
    txt_path = os.path.join(out_dir, key, "examples.txt")
    with open(txt_path, "r") as f:
        content = f.read()

    pattern = re.compile(
        r"--- Exemplo (\d+) \(Classe real: (.*?)\) ---\n"
        r"Gerada : (.*?)\n"
        r"Ref 1  : (.*?)\n"
    )
    entries = pattern.findall(content)

    data = load_coco_dominant10()
    test_imgs = data["test"]["images"]

    rows = (len(entries) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 3.2 * rows))
    axes_list = list(axes.flat) if hasattr(axes, "flat") else [axes]

    for ax, (idx_str, cls_name, pred, ref1) in zip(axes_list, entries):
        img = torch.as_tensor(test_imgs[int(idx_str)])
        if img.ndim == 3 and img.shape[0] == 3:  # converte (C, H, W) -> (H, W, C)
            img = img.permute(1, 2, 0)
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(
            f"[{cls_name}] Pred: {pred}\nRef: {ref1}",
            fontsize=8.5, loc="left", wrap=True
        )

    for ax in axes_list[len(entries):]:
        ax.axis("off")

    fig.tight_layout()
    save_path = os.path.join(out_dir, key, "examples_grid.png")
    fig.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Grelha de imagens guardada em: {save_path}")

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


def get_pretrained_encoder(cls_key, seed, device, ckpt_dir="checkpoints"):
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{cls_key}_seed{seed}.pt")
    cfg = EXPERIMENTS[cls_key]

    if not os.path.exists(ckpt_path):
        print(f"Training pre-trained encoder: '{cls_key}' (seed {seed})...")
        set_seed(seed)
        train_loader, val_loader, _ = load_classification_data(batch_size=128)
        clf = cfg["make_model"]()
        opt = cfg["make_optimizer"](clf)
        sched = cfg["make_scheduler"](opt) if cfg["make_scheduler"] else None

        def loss_fn(m, batch):
            x, y = batch
            return F.cross_entropy(m(x), y)

        @torch.no_grad()
        def val_acc_fn(m):
            m.eval()
            correct = total = 0
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                correct += (m(x).argmax(dim=1) == y).sum().item()
                total += y.size(0)
            return correct / total

        train(
            clf, opt, loss_fn, train_loader, val_acc_fn,
            epochs=cfg["epochs"], patience=cfg["patience"],
            scheduler=sched, device=device,
        )
        torch.save(clf.state_dict(), ckpt_path)

    encoder = cfg["make_model"]()
    encoder.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    return encoder

def plot_examples_grid(key, out_dir="results", cols=2):
    txt_path = os.path.join(out_dir, key, "examples.txt")
    with open(txt_path, "r") as f:
        content = f.read()

    pattern = re.compile(
        r"--- Exemplo (\d+) \(Classe real: (.*?)\) ---\n"
        r"Gerada : (.*?)\n"
        r"Ref 1  : (.*?)\n"
    )
    entries = pattern.findall(content)

    data = load_coco_dominant10()
    test_imgs = data["test"]["images"]

    rows = (len(entries) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 3.2 * rows))
    axes_list = list(axes.flat) if hasattr(axes, "flat") else [axes]

    for ax, (idx_str, cls_name, pred, ref1) in zip(axes_list, entries):
        img = torch.as_tensor(test_imgs[int(idx_str)])
        if img.ndim == 3 and img.shape[0] == 3:  # converte (C, H, W) -> (H, W, C)
            img = img.permute(1, 2, 0)
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(
            f"[{cls_name}] Pred: {pred}\nRef: {ref1}",
            fontsize=8.5, loc="left", wrap=True
        )

    for ax in axes_list[len(entries):]:
        ax.axis("off")

    fig.tight_layout()
    save_path = os.path.join(out_dir, key, "examples_grid.png")
    fig.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Image grid stored in: {save_path}")

@torch.no_grad()
def evaluate_beam_search(key, cfg, data, vocab, img_loaders, show_examples_fn, device, seed=64):
    _, _, test_img = img_loaders
    raw_refs, gold_labels = data["test"]["captions"], data["test"]["labels"]
    references = [[tokenize(ref) for ref in img_refs] for img_refs in raw_refs]

    model = cfg["make_model"](vocab, seed, device).to(device)
    model.load_state_dict(torch.load(os.path.join("results", key, f"model_seed{seed}.pt"), map_location=device, weights_only=True))
    model.eval()

    # Sanity check: Greedy vs B=1
    greedy_hyps = [tokenize(vocab.decode(s)) for imgs, _ in test_img for s in model.generate(imgs.to(device), max_length=25)]
    beam1_hyps = [tokenize(vocab.decode(s)) for imgs, _ in test_img for s in model.beam_search(imgs.to(device), max_length=25, beam_width=1, length_norm=False)]
    print(f"[Sanity Check] Greedy vs B=1 idênticas: {sum(g == b for g, b in zip(greedy_hyps, beam1_hyps))}/{len(greedy_hyps)}")

    summary = {}
    for bw, lnorm in [(1, False), (3, False), (3, True), (5, False), (5, True)]:
        t0 = time.time()
        hyps = [tokenize(vocab.decode(s)) for imgs, _ in test_img for s in model.beam_search(imgs.to(device), max_length=25, beam_width=bw, length_norm=lnorm, alpha=0.7)]
        elapsed = time.time() - t0
        res = {
            "bleu4": bleu4(hyps, references),
            "class_mention": class_mention_accuracy(hyps, gold_labels),
            "distinct_1": distinct_ngrams(hyps, 1),
            "distinct_2": distinct_ngrams(hyps, 2),
            "avg_len": round(sum(len(h) for h in hyps) / len(hyps), 2),
            "time_sec": round(elapsed, 2),
        }
        label = f"B={bw}_norm={lnorm}"
        summary[label] = res
        print(f"[{label}] BLEU-4: {res['bleu4']:.2f} | Class: {res['class_mention']:.3f} | Dist-1/2: {res['distinct_1']}/{res['distinct_2']} | Len: {res['avg_len']} | Time: {res['time_sec']}s")
        if bw == 5 and lnorm:
            show_examples_fn(hyps, raw_refs, gold_labels)

    with open(os.path.join("results", key, "beam_results.json"), "w") as f:
        json.dump(summary, f, indent=2)