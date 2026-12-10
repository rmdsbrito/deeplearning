"""Q4.1 (bonus): a Transformer captioner trained from scratch.

Encoder: the CNN from Part 2 (classify.CNN) without its global pooling and classifier, so that it
returns a grid of 8x8 feature vectors (one per image region). Each region becomes a "visual token"
(linear projection + learned 2-D positional embedding).

Decoder: a small GPT-2-style Transformer decoder (pre-LayerNorm blocks), written by hand. Each
block has
    1. causal (masked) multi-head self-attention over the caption tokens,
    2. multi-head cross-attention from the caption tokens to the visual tokens   (mode "cross"),
    3. a position-wise MLP (Linear -> GELU -> Linear),
each wrapped in a residual connection. Only nn.MultiheadAttention is used from PyTorch; the
blocks themselves (nn.TransformerDecoderLayer & co. are NOT used).

Alternatively (mode "prefix"), the cross-attention is dropped and the visual tokens are prepended
to the caption as a prefix: caption tokens attend (causally) to the whole prefix and to the
previous caption tokens, prefix tokens attend to each other.

Usage (from the src/ folder):
    python transformer_caption.py                          # default config, 3 seeds
    python transformer_caption.py --seeds 64 --epochs 5    # quick run
    python transformer_caption.py --pretrained-cnn ../saves/CNN_best_3seeds/model.pt --freeze-encoder
    python transformer_caption.py --mode prefix
    python transformer_caption.py --view output/transformer/<run_dir>   # attention maps only

Outputs (output/transformer/<name>_<timestamp>/): results.json (config, #params, training time,
per-seed and mean +/- std metrics), curves.png (train/val loss and perplexity, val BLEU-4),
examples.txt (generated captions for test images), attention.png (cross-attention maps),
model.pt (last seed).
"""

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn

from classify import CNN
from data import caption_loaders, channel_stats, image_loaders
from load_data import CLASSES, load_coco_dominant10
from metrics import bleu4, class_mention_accuracy, distinct_ngrams
from train import count_parameters, get_device, set_seed, train
from utils import make_warmup_cosine_scheduler
from vocab import Vocab, tokenize


# ============================================================================ model: encoder
class CNNGridEncoder(nn.Module):
    """CNN feature extractor that keeps the spatial grid: (B, 3, 64, 64) -> (B, H*W, d_model).

    It reuses the convolutional blocks of classify.CNN (dropping AdaptiveAvgPool, Flatten, Dropout
    and the final Linear), so a CNN trained on classification in Part 2 can be plugged in.
    """

    def __init__(self, d_model, cnn=None, channels=(32, 64, 64), dropout=0.1, freeze=False):
        super().__init__()
        cnn = cnn if cnn is not None else CNN(channels=channels, dropout=dropout)
        convs = [m for m in cnn.net if not isinstance(m, (nn.AdaptiveAvgPool2d, nn.Flatten,
                                                          nn.Dropout, nn.Linear))]
        self.features = nn.Sequential(*convs)
        feat_dim = [m for m in convs if isinstance(m, nn.Conv2d)][-1].out_channels
        num_pools = sum(isinstance(m, nn.MaxPool2d) for m in convs)
        self.grid = 64 // 2 ** num_pools                     # 8 for the default CNN
        self.freeze = freeze
        if freeze:
            for p in self.features.parameters():
                p.requires_grad = False
        self.proj = nn.Linear(feat_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, self.grid * self.grid, d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.norm = nn.LayerNorm(d_model)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:                     # frozen CNN: keep BatchNorm stats and dropout fixed
            self.features.eval()
        return self

    def forward(self, images):
        f = self.features(images)                            # (B, C, H, W)
        f = f.flatten(2).transpose(1, 2)                     # (B, H*W, C), row-major regions
        return self.norm(self.proj(f) + self.pos)            # (B, H*W, d_model)


# ============================================================================ model: decoder
class DecoderBlock(nn.Module):
    """Pre-LN Transformer decoder block (GPT-2 style), optionally with cross-attention."""

    def __init__(self, d_model, n_heads, d_ff, dropout, cross_attention=True):
        super().__init__()
        self.ln_self = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_attention = cross_attention
        if cross_attention:
            self.ln_cross = nn.LayerNorm(d_model)
            self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                                    batch_first=True)
        self.ln_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model),
                                nn.Dropout(dropout))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, attn_mask, key_padding_mask=None, memory=None, need_weights=False):
        h = self.ln_self(x)
        h, _ = self.self_attn(h, h, h, attn_mask=attn_mask, key_padding_mask=key_padding_mask,
                              need_weights=False)
        x = x + self.drop(h)
        weights = None
        if self.cross_attention:
            h = self.ln_cross(x)
            h, weights = self.cross_attn(h, memory, memory, need_weights=need_weights,
                                         average_attn_weights=True)   # (B, T, H*W) if asked
            x = x + self.drop(h)
        x = x + self.ff(self.ln_ff(x))
        return x, weights


class TransformerCaptioner(nn.Module):
    """CNN grid encoder + Transformer decoder.

    Args:
        mode: "cross" (cross-attention to the 8x8 grid of CNN features) or "prefix" (the visual
            tokens are prepended to the caption and the decoder uses self-attention only)
    """

    def __init__(self, vocab_size, pad_id, bos_id, eos_id, d_model=256, n_layers=3, n_heads=4,
                 d_ff=1024, dropout=0.1, max_len=64, mode="cross", cnn=None,
                 freeze_encoder=False, tie_weights=True):
        super().__init__()
        assert mode in ("cross", "prefix")
        self.pad_id, self.bos_id, self.eos_id = pad_id, bos_id, eos_id
        self.mode = mode
        self.max_len = max_len
        self.encoder = CNNGridEncoder(d_model, cnn=cnn, dropout=dropout, freeze=freeze_encoder)
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len, d_model)
        if mode == "prefix":
            self.type_emb = nn.Embedding(2, d_model)          # 0 = visual token, 1 = word token
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            DecoderBlock(d_model, n_heads, d_ff, dropout, cross_attention=mode == "cross")
            for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init_weights)
        if tie_weights:                                       # as in GPT-2
            self.head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
            if m.padding_idx is not None:
                with torch.no_grad():
                    m.weight[m.padding_idx].zero_()

    @staticmethod
    def causal_mask(T, P, device):
        """Boolean attention mask (True = NOT allowed) for P prefix tokens followed by T caption
        tokens: prefix tokens see the whole prefix, caption token t sees the prefix and the caption
        tokens <= t. With P = 0 this is the usual causal (upper-triangular) mask."""
        n = P + T
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=device), diagonal=1)
        mask[:, :P] = False
        return mask

    def decode(self, memory, tokens, need_weights=False):
        """memory: (B, R, d) visual tokens; tokens: (B, T) ids. Returns logits (B, T, V) and,
        if need_weights, the list (one per layer) of cross-attention weights (B, T, R)."""
        B, T = tokens.shape
        pos = torch.arange(T, device=tokens.device)
        x = self.tok_emb(tokens) + self.pos_emb(pos)
        pad_mask = tokens == self.pad_id
        P = 0
        if self.mode == "prefix":
            P = memory.size(1)
            x = x + self.type_emb.weight[1]
            x = torch.cat([memory + self.type_emb.weight[0], x], dim=1)
            pad_mask = torch.cat([torch.zeros(B, P, dtype=torch.bool, device=x.device), pad_mask], 1)
        x = self.drop(x)
        mask = self.causal_mask(T, P, x.device)
        # Padding only appears after <eos>, and those positions are ignored in the loss; masking
        # the padded keys as well keeps the computation for real tokens exactly as at inference.
        all_weights = []
        for block in self.blocks:
            x, w = block(x, mask, key_padding_mask=pad_mask, memory=memory,
                         need_weights=need_weights)
            all_weights.append(w)
        x = self.ln_f(x[:, P:])
        return self.head(x), all_weights

    def forward(self, images, captions):
        """Teacher forcing: predicts captions[:, 1:] from captions[:, :-1]. Returns (B, T-1, V)."""
        memory = self.encoder(images)
        logits, _ = self.decode(memory, captions[:, :-1])
        return logits

    @torch.no_grad()
    def generate(self, images, max_length=25, return_attention=False):
        """Greedy decoding. Returns token ids (B, L) (generation stops once every caption has
        produced <eos>) and, if return_attention, the cross-attention weights of the last layer
        for each generated token, (B, L, R)."""
        memory = self.encoder(images)
        B = images.size(0)
        tokens = torch.full((B, 1), self.bos_id, dtype=torch.long, device=images.device)
        finished = torch.zeros(B, dtype=torch.bool, device=images.device)
        max_length = min(max_length, self.max_len - 1)
        attn = None
        for _ in range(max_length):
            # (no KV cache: captions are short, so recomputing the prefix is cheap)
            logits, weights = self.decode(memory, tokens,
                                          need_weights=return_attention and self.mode == "cross")
            next_tok = logits[:, -1].argmax(-1)
            next_tok = next_tok.masked_fill(finished, self.pad_id)
            tokens = torch.cat([tokens, next_tok[:, None]], dim=1)
            if return_attention and weights[-1] is not None:
                attn = weights[-1]                      # (B, t, R): last layer, mean over heads
            finished |= next_tok == self.eos_id
            if finished.all():
                break
        if return_attention:
            return tokens[:, 1:], attn
        return tokens[:, 1:]


# ============================================================================ evaluation
def ids_to_tokens(ids, vocab):
    """Token ids -> list of words, stopping at <eos> and dropping special tokens."""
    return vocab.decode(ids).split()


@torch.no_grad()
def caption_loss(model, cap_loader, pad_id, device):
    """Mean token-level cross-entropy (padding ignored) and perplexity on a caption loader."""
    model.eval()
    total, count = 0.0, 0
    for images, captions in cap_loader:
        images, captions = images.to(device), captions.to(device)
        logits = model(images, captions)
        targets = captions[:, 1:]
        total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                                 ignore_index=pad_id, reduction="sum").item()
        count += (targets != pad_id).sum().item()
    loss = total / count
    return loss, math.exp(loss)


@torch.no_grad()
def generate_all(model, img_loader, vocab, device, max_length=25):
    model.eval()
    hyps = []
    for images, _ in img_loader:
        for ids in model.generate(images.to(device), max_length=max_length).cpu():
            hyps.append(ids_to_tokens(ids, vocab))
    return hyps


def caption_metrics(hyps, raw_refs, labels):
    refs = [[tokenize(r) for r in refs] for refs in raw_refs]
    return {
        "bleu4": bleu4(hyps, refs),
        "class_mention": class_mention_accuracy(hyps, labels),
        "distinct_1": distinct_ngrams(hyps, 1),
        "distinct_2": distinct_ngrams(hyps, 2),
        "avg_length": sum(map(len, hyps)) / max(1, len(hyps)),
    }


# ============================================================================ data
def load_captioning_data(batch_size=64, min_freq=2, flip=False):
    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])
    vocab = Vocab(data, min_freq=min_freq)
    pad_id = vocab.word2idx["<pad>"]
    cap = caption_loaders(data, vocab.encode, pad_id, batch_size, mean=mean, std=std, flip=flip)
    img = image_loaders(data, batch_size, mean, std, flip=False)
    return data, vocab, cap, img, (mean, std)


def load_cnn(path):
    """Load a full CNN pickled by classify.py (which pickles it as __main__.CNN)."""
    main = sys.modules["__main__"]
    if not hasattr(main, "CNN"):
        main.CNN = CNN
    model = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(model, dict):                                 # a state_dict instead
        cnn = CNN()
        cnn.load_state_dict(model)
        model = cnn
    return model


# ============================================================================ experiment
def make_model(vocab, cfg):
    cnn = load_cnn(cfg["pretrained_cnn"]) if cfg["pretrained_cnn"] else None
    return TransformerCaptioner(
        len(vocab), vocab.word2idx["<pad>"], vocab.word2idx["<bos>"], vocab.word2idx["<eos>"],
        d_model=cfg["d_model"], n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
        d_ff=cfg["d_ff"], dropout=cfg["dropout"], mode=cfg["mode"], cnn=cnn,
        freeze_encoder=cfg["freeze_encoder"])


def run_seed(seed, cfg, data, vocab, cap_loaders, img_loaders, device):
    train_cap, val_cap, test_cap = cap_loaders
    _, val_img, test_img = img_loaders
    pad_id = vocab.word2idx["<pad>"]

    set_seed(seed)
    model = make_model(vocab, cfg).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    # no weight decay on biases, LayerNorm and embeddings (standard for Transformers)
    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2
             and "emb" not in n and "pos" not in n]
    decay_ids = {id(p) for p in decay}
    no_decay = [p for p in params if id(p) not in decay_ids]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                                   {"params": no_decay, "weight_decay": 0.0}],
                                  lr=cfg["lr"], betas=(0.9, 0.98))
    scheduler = make_warmup_cosine_scheduler(optimizer, warmup_epochs=cfg["warmup_epochs"],
                                             epochs=cfg["epochs"])

    def loss_fn(model, batch):
        images, captions = batch
        logits = model(images, captions)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), captions[:, 1:].reshape(-1),
                               ignore_index=pad_id, label_smoothing=cfg["label_smoothing"])

    val_losses = []

    def val_score_fn(model):
        # model selection on validation BLEU-4 (greedy); the validation loss is logged as well
        val_losses.append(caption_loss(model, val_cap, pad_id, device)[0])
        hyps = generate_all(model, val_img, vocab, device, cfg["max_gen_len"])
        return caption_metrics(hyps, data["validation"]["captions"],
                               data["validation"]["labels"])["bleu4"]

    history = train(model, optimizer, loss_fn, train_cap, val_score_fn, cfg["epochs"],
                    scheduler=scheduler, patience=cfg["patience"], grad_clip=cfg["grad_clip"],
                    device=device)
    history["val_loss"] = val_losses

    results = {"seed": seed, "history": history,
               "train_seconds": sum(history["seconds"])}
    for split, cap, img in (("validation", val_cap, val_img), ("test", test_cap, test_img)):
        loss, ppl = caption_loss(model, cap, pad_id, device)
        hyps = generate_all(model, img, vocab, device, cfg["max_gen_len"])
        m = caption_metrics(hyps, data[split]["captions"], data[split]["labels"])
        results[split] = {"loss": loss, "perplexity": ppl, **m}
        results[f"{split}_hyps"] = hyps
    print(f"seed {seed}: test BLEU-4 {results['test']['bleu4']:.2f} | "
          f"PPL {results['test']['perplexity']:.2f} | "
          f"class mention {results['test']['class_mention']:.3f} | "
          f"train time {results['train_seconds']:.0f}s")
    return model, results


def mean_std(values):
    t = torch.tensor(values, dtype=torch.float64)
    return {"mean": t.mean().item(), "std": t.std(unbiased=True).item() if len(t) > 1 else 0.0}


# ============================================================================ plots
def plot_curves(histories, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for i, h in enumerate(histories):
        ep = range(1, len(h["train_loss"]) + 1)
        a = 1.0 if i == 0 else 0.4
        axes[0].plot(ep, h["train_loss"], color="tab:blue", alpha=a,
                     label="train" if i == 0 else None)
        axes[0].plot(ep, h["val_loss"], color="tab:orange", alpha=a,
                     label="validation" if i == 0 else None)
        axes[1].plot(ep, [math.exp(x) for x in h["train_loss"]], color="tab:blue", alpha=a,
                     label="train" if i == 0 else None)
        axes[1].plot(ep, [math.exp(x) for x in h["val_loss"]], color="tab:orange", alpha=a,
                     label="validation" if i == 0 else None)
        axes[2].plot(ep, h["val_score"], color="tab:red", alpha=a)
    axes[0].set_ylabel("Cross-entropy")
    axes[1].set_ylabel("Perplexity")
    axes[1].set_yscale("log")
    axes[2].set_ylabel("Validation BLEU-4 (greedy)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
    axes[0].legend()
    axes[1].legend()
    fig.suptitle("Transformer captioner (one line per seed)")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_attention(model, data, vocab, mean, std, device, path, indices=(0, 1, 2, 3),
                   max_words=8):
    """For a few test images, show the last-layer cross-attention (mean over heads) over the 8x8
    grid of image regions for each generated word, upsampled and overlaid on the image."""
    if model.mode != "cross":
        print("attention maps are only available in 'cross' mode")
        return
    model.eval()
    raw = data["test"]["images"][list(indices)]
    images = ((raw.float() / 255 - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)).to(device)
    ids, attn = model.generate(images, max_length=max_words, return_attention=True)
    g = model.encoder.grid
    fig, axes = plt.subplots(len(indices), max_words + 1,
                             figsize=(1.6 * (max_words + 1), 1.8 * len(indices)), squeeze=False)
    for r, idx in enumerate(indices):
        img = raw[r].permute(1, 2, 0)
        words = [vocab.idx2word[int(t)] for t in ids[r]]
        if "<eos>" in words:
            words = words[:words.index("<eos>") + 1]
        axes[r, 0].imshow(img)
        axes[r, 0].set_title(CLASSES[int(data["test"]["labels"][idx])], fontsize=8)
        for c, word in enumerate(words[:max_words]):
            a = attn[r, c].view(1, 1, g, g)
            a = F.interpolate(a, size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
            a = (a - a.min()) / (a.max() - a.min() + 1e-8)
            axes[r, c + 1].imshow(img)
            axes[r, c + 1].imshow(a.cpu(), cmap="jet", alpha=0.5)
            axes[r, c + 1].set_title(word, fontsize=8)
        for ax in axes[r]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_examples(path, results, data, indices):
    hyps = results["test_hyps"]
    with open(path, "w") as f:
        for i in indices:
            f.write(f"--- test image {i} (class: {CLASSES[int(data['test']['labels'][i])]}) ---\n")
            f.write(f"generated: {' '.join(hyps[i])}\n")
            for j, ref in enumerate(data["test"]["captions"][i]):
                f.write(f"ref {j + 1}:     {ref}\n")
            f.write("\n")


# ============================================================================ main
DEFAULTS = {
    "name": "Transformer",
    "mode": "cross",
    "d_model": 256, "n_layers": 3, "n_heads": 4, "d_ff": 1024, "dropout": 0.1,
    "pretrained_cnn": None, "freeze_encoder": False,
    "batch_size": 64, "min_freq": 2,
    "lr": 5e-4, "weight_decay": 0.01, "label_smoothing": 0.0,
    "epochs": 20, "warmup_epochs": 2, "patience": 5, "grad_clip": 1.0,
    "max_gen_len": 25,
    "seeds": [64, 65, 66],
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for k, v in DEFAULTS.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            p.add_argument(flag, action="store_true", default=v)
        elif isinstance(v, list):
            p.add_argument(flag, type=int, nargs="+", default=v)
        elif v is None:
            p.add_argument(flag, type=str, default=v)
        else:
            p.add_argument(flag, type=type(v), default=v)
    # (fora do for!)
    p.add_argument("--view", type=str, default=None,
                   help="run dir with model.pt: only redraw the attention maps")
    p.add_argument("--replot", type=str, default=None,
                   help="run dir with results.json: only redraw curves.png (no data needed)")
    return vars(p.parse_args())


def main():
    cfg = parse_args()
    if cfg["replot"]:
        run_dir = Path(cfg["replot"])
        if run_dir.is_file():                          # also accept .../results.json
            run_dir = run_dir.parent
        runs = json.loads((run_dir / "results.json").read_text())["runs"]
        plot_curves([r["history"] for r in runs], run_dir / "curves.png")
        print(f"Saved {run_dir / 'curves.png'}")
        return

    device = get_device()
    print(f"Device: {device}")
    data, vocab, cap_loaders, img_loaders, (mean, std) = load_captioning_data(
        cfg["batch_size"], cfg["min_freq"])
    print(f"Vocabulary size: {len(vocab)}")

    if cfg["view"]:
        run_dir = Path(cfg["view"])
        model = torch.load(run_dir / "model.pt", map_location=device, weights_only=False)
        plot_attention(model, data, vocab, mean, std, device, run_dir / "attention.png")
        print(f"Saved {run_dir / 'attention.png'}")
        return

    all_results, model = [], None
    for seed in cfg["seeds"]:
        print(f"\n=== {cfg['name']} | seed {seed} ===")
        model, res = run_seed(seed, cfg, data, vocab, cap_loaders, img_loaders, device)
        all_results.append(res)

    n_params = count_parameters(model)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"\n{model}\nTrainable parameters: {n_params} (total {n_total})")

    summary = {}
    for split in ("validation", "test"):
        summary[split] = {k: mean_std([r[split][k] for r in all_results])
                          for k in all_results[0][split]}
    summary["train_seconds"] = mean_std([r["train_seconds"] for r in all_results])
    summary["seconds_per_epoch"] = mean_std(
        [r["train_seconds"] / len(r["history"]["seconds"]) for r in all_results])
    summary["best_epoch"] = mean_std([r["history"]["best_epoch"] for r in all_results])

    print("\nTest (mean +/- std over seeds):")
    for k, v in summary["test"].items():
        print(f"  {k:>14}: {v['mean']:.4f} +/- {v['std']:.4f}")
    print(f"  training time: {summary['train_seconds']['mean']:.0f} +/- "
          f"{summary['train_seconds']['std']:.0f} s "
          f"({summary['seconds_per_epoch']['mean']:.1f} s/epoch)")

    out = Path("output/transformer") / f"{cfg['name']}_{cfg['mode']}_" \
                                        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({
        "config": cfg, "device": str(device), "vocab_size": len(vocab),
        "trainable_parameters": n_params, "total_parameters": n_total,
        "parameters_encoder": sum(p.numel() for p in model.encoder.parameters()),
        "model": str(model), "summary": summary,
        "runs": [{k: v for k, v in r.items() if not k.endswith("_hyps")} for r in all_results],
    }, indent=2, default=str))
    write_examples(out / "examples.txt", all_results[-1], data, indices=range(12))
    (out / "test_captions.json").write_text(json.dumps(
        {f"seed_{r['seed']}": [" ".join(h) for h in r["test_hyps"]] for r in all_results},
        indent=1))
    torch.save(model, out / "model.pt")
    print(f"Saved results to {out}")
    plot_curves([r["history"] for r in all_results], out / "curves.png")
    plot_attention(model, data, vocab, mean, std, device, out / "attention.png")
    print(f"Saved figures to {out}")


if __name__ == "__main__":
    main()
