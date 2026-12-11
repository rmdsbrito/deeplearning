"""Q4.2 (bonus): captioning with pretrained models.

Three systems, so that the effect of a pretrained *encoder* and of a pretrained *decoder* can be
separated (the from-scratch baseline is the Q4.1 Transformer: CNN trained from scratch + Transformer
decoder trained from scratch):

  --system resnet   ImageNet ResNet-18 (torchvision), frozen  -> 7x7 grid of 512-d features
                    + the Q4.1 Transformer decoder (from scratch, cross-attention to the grid)
  --system clip     CLIP ViT-B/32 image encoder (Hugging Face), frozen -> 7x7 grid of 768-d patch
                    tokens + the same Q4.1 Transformer decoder (from scratch)
  --system gpt2     CLIP ViT-B/32 image embedding (512-d), frozen -> MLP mapping network -> prefix of
                    10 GPT-2 embeddings -> pretrained GPT-2 (124M) fine-tuned (or frozen with
                    --freeze-gpt2), as in ClipCap (Mokady et al., 2021)

The encoders are frozen, so their features are computed once (64x64 images upsampled to 224x224,
with each model's own normalization) and cached in data/features_<encoder>.pt; the caption models
are then trained on the cached features, with the same protocol as Q4.1 (AdamW, warm-up + cosine,
gradient clipping, early stopping on validation BLEU-4 with greedy decoding, seeds 64/65/66).
Captions are always evaluated with our own tokenizer (vocab.tokenize), so BLEU-4, class mention
and distinct-n are comparable across all systems. The perplexity of the gpt2 system is per GPT-2
BPE token, so it is NOT comparable with the word-level perplexity of the other systems.

Usage (from src/; needs a GPU and internet access to download the pretrained weights):
    pip install transformers
    python pretrained_caption.py --system resnet
    python pretrained_caption.py --system clip
    python pretrained_caption.py --system gpt2
    python pretrained_caption.py --system gpt2 --freeze-gpt2 --name GPT2frozen

Outputs: output/pretrained/<name>_<timestamp>/ with results.json (same format as
transformer_caption.py, so compare_captioners.py can read it), curves.png, examples.txt,
test_captions.json and, for resnet/clip, attention.png.
"""

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

import transformer_caption as tc          # also sets the non-interactive matplotlib backend
from load_data import CLASSES, DEFAULT_ROOT, SPLITS, load_coco_dominant10
from train import count_parameters, get_device, set_seed, train
from utils import make_warmup_cosine_scheduler
from vocab import Vocab, tokenize

plt = tc.plt

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
CLIP_NAME = "openai/clip-vit-base-patch32"


# ============================================================================ frozen encoders
def preprocess(images_uint8, mean, std, size=224):
    """uint8 (B, 3, 64, 64) -> float (B, 3, size, size), upsampled and normalized."""
    x = images_uint8.float() / 255.0
    x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)
    mean = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def build_encoder(name, pretrained=True):
    """Return (forward_fn, n_params). forward_fn(uint8 images on device) -> (grid (B,49,C), pooled (B,D))."""
    if name == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        body = nn.Sequential(*list(net.children())[:-2])          # up to layer4: (B, 512, 7, 7)

        def forward(images):
            f = body(preprocess(images, IMAGENET_MEAN, IMAGENET_STD))
            return f.flatten(2).transpose(1, 2), f.mean(dim=(2, 3))
        return body, forward, sum(p.numel() for p in body.parameters())

    if name == "clip":
        from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection
        if pretrained:
            net = CLIPVisionModelWithProjection.from_pretrained(CLIP_NAME)
        else:                                                     # offline smoke tests only
            net = CLIPVisionModelWithProjection(CLIPVisionConfig(
                hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                num_attention_heads=2, projection_dim=32, image_size=224, patch_size=32))

        def forward(images):
            out = net(pixel_values=preprocess(images, CLIP_MEAN, CLIP_STD))
            return out.last_hidden_state[:, 1:], out.image_embeds  # 49 patch tokens, CLIP embedding
        return net, forward, sum(p.numel() for p in net.parameters())
    raise ValueError(name)


@torch.no_grad()
def extract_features(name, data, device, pretrained=True, batch_size=128):
    """Compute (or load from the cache) the frozen encoder's features for every split."""
    cache = Path(DEFAULT_ROOT) / f"features_{name}{'' if pretrained else '_random'}.pt"
    if cache.exists():
        print(f"Loading cached features from {cache}")
        return torch.load(cache, weights_only=True)
    module, forward, n_params = build_encoder(name, pretrained)
    module.to(device).eval()
    feats = {"encoder_parameters": n_params}
    start = time.time()
    for split in SPLITS:
        grids, pooled = [], []
        images = data[split]["images"]
        for i in range(0, len(images), batch_size):
            g, p = forward(images[i:i + batch_size].to(device))
            grids.append(g.half().cpu())
            pooled.append(p.float().cpu())
        feats[split] = {"grid": torch.cat(grids), "pooled": torch.cat(pooled)}
        print(f"{name} features {split}: grid {tuple(feats[split]['grid'].shape)}, "
              f"pooled {tuple(feats[split]['pooled'].shape)}")
    feats["extraction_seconds"] = time.time() - start
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(feats, cache)
    print(f"Feature extraction took {feats['extraction_seconds']:.1f}s; cached in {cache}")
    del module
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return feats


# ============================================================================ datasets
class FeatureCaptionDataset(Dataset):
    """One item per (image, caption) pair: (features of the image, encoded caption)."""

    def __init__(self, features, captions, encode):
        self.features = features
        self.pairs = [(i, torch.tensor(encode(c), dtype=torch.long))
                      for i, caps in enumerate(captions) for c in caps]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, p):
        i, caption = self.pairs[p]
        return self.features[i].float(), caption


class FeatureImageDataset(Dataset):
    """One item per image: (features, label), in dataset order (used for generation)."""

    def __init__(self, features, labels):
        self.features, self.labels = features, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.features[i].float(), self.labels[i]


def pad_collate(pad_id):
    def collate(batch):
        feats, caps = zip(*batch)
        return torch.stack(feats), pad_sequence(caps, batch_first=True, padding_value=pad_id)
    return collate


def feature_loaders(data, feats, key, encode, pad_id, batch_size):
    cap, img = [], []
    for split in SPLITS:
        f = feats[split][key]
        cap.append(DataLoader(FeatureCaptionDataset(f, data[split]["captions"], encode),
                              batch_size=batch_size, shuffle=split == "train",
                              collate_fn=pad_collate(pad_id)))
        img.append(DataLoader(FeatureImageDataset(f, data[split]["labels"]),
                              batch_size=batch_size, shuffle=False))
    return cap, img


# ============================================================================ models
class FeatureGridEncoder(nn.Module):
    """Replaces CNNGridEncoder: projects cached (frozen) grid features to visual tokens."""

    def __init__(self, feat_dim, d_model, grid=7):
        super().__init__()
        self.grid = grid
        self.proj = nn.Linear(feat_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, grid * grid, d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, feats):                      # (B, 49, feat_dim)
        return self.norm(self.proj(feats) + self.pos)


def make_transformer_on_features(vocab, feat_dim, cfg):
    model = tc.TransformerCaptioner(
        len(vocab), vocab.word2idx["<pad>"], vocab.word2idx["<bos>"], vocab.word2idx["<eos>"],
        d_model=cfg["d_model"], n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
        d_ff=cfg["d_ff"], dropout=cfg["dropout"], mode="cross")
    model.encoder = FeatureGridEncoder(feat_dim, cfg["d_model"])   # drop the CNN
    return model


class ClipCapGPT2(nn.Module):
    """CLIP embedding -> MLP -> prefix of `prefix_len` GPT-2 token embeddings -> GPT-2."""

    def __init__(self, clip_dim, prefix_len=10, gpt2_name="gpt2", freeze_gpt2=False,
                 pretrained=True):
        super().__init__()
        from transformers import GPT2Config, GPT2LMHeadModel
        if pretrained:
            self.gpt = GPT2LMHeadModel.from_pretrained(gpt2_name)
        else:                                                         # offline smoke tests only
            self.gpt = GPT2LMHeadModel(GPT2Config(n_layer=2, n_head=2, n_embd=64,
                                                  vocab_size=50257, n_positions=128))
        d = self.gpt.config.n_embd
        self.prefix_len = prefix_len
        self.mapper = nn.Sequential(nn.Linear(clip_dim, d * prefix_len // 2), nn.Tanh(),
                                    nn.Linear(d * prefix_len // 2, d * prefix_len))
        self.freeze_gpt2 = freeze_gpt2
        if freeze_gpt2:
            for p in self.gpt.parameters():
                p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_gpt2:
            self.gpt.eval()
        return self

    def prefix(self, clip_emb):
        return self.mapper(clip_emb).view(clip_emb.size(0), self.prefix_len, -1)

    def forward(self, clip_emb, tokens, mask):
        """Logits (B, T, V) predicting tokens[:, t] from the prefix and tokens[:, :t]."""
        emb = torch.cat([self.prefix(clip_emb), self.gpt.transformer.wte(tokens)], dim=1)
        attn = torch.cat([torch.ones(mask.size(0), self.prefix_len, device=mask.device,
                                     dtype=mask.dtype), mask], dim=1)
        logits = self.gpt(inputs_embeds=emb, attention_mask=attn).logits
        return logits[:, self.prefix_len - 1:-1]

    @torch.no_grad()
    def generate(self, clip_emb, eos_id, max_length=25):
        """Greedy decoding with GPT-2's key/value cache. Returns a list of token-id lists."""
        out = self.gpt(inputs_embeds=self.prefix(clip_emb), use_cache=True)
        past, logits = out.past_key_values, out.logits[:, -1]
        B = clip_emb.size(0)
        finished = torch.zeros(B, dtype=torch.bool, device=clip_emb.device)
        generated = []
        for _ in range(max_length):
            tok = logits.argmax(-1)
            generated.append(tok)
            finished |= tok == eos_id
            if finished.all():
                break
            out = self.gpt(input_ids=tok[:, None], past_key_values=past, use_cache=True)
            past, logits = out.past_key_values, out.logits[:, -1]
        ids = torch.stack(generated, 1).tolist()
        return [row[:row.index(eos_id)] if eos_id in row else row for row in ids]


# ============================================================================ GPT-2 data / eval
class GPT2CaptionDataset(Dataset):
    def __init__(self, clip_emb, captions, tokenizer, max_tokens=40):
        eos = tokenizer.eos_token_id
        self.clip_emb = clip_emb
        self.pairs = [(i, torch.tensor(tokenizer.encode(c.strip())[:max_tokens - 1] + [eos]))
                      for i, caps in enumerate(captions) for c in caps]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, p):
        i, ids = self.pairs[p]
        return self.clip_emb[i], ids


def gpt2_collate(batch):
    emb, ids = zip(*batch)
    mask = pad_sequence([torch.ones(len(t), dtype=torch.long) for t in ids], batch_first=True)
    return torch.stack(emb), pad_sequence(ids, batch_first=True, padding_value=0), mask


def gpt2_loaders(data, feats, tokenizer, batch_size):
    cap, img = [], []
    for split in SPLITS:
        e = feats[split]["pooled"]
        cap.append(DataLoader(GPT2CaptionDataset(e, data[split]["captions"], tokenizer),
                              batch_size=batch_size, shuffle=split == "train",
                              collate_fn=gpt2_collate))
        img.append(DataLoader(FeatureImageDataset(e, data[split]["labels"]),
                              batch_size=batch_size, shuffle=False))
    return cap, img


def gpt2_token_loss(model, batch, reduction="mean"):
    emb, ids, mask = batch
    logits = model(emb, ids, mask)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids.reshape(-1), reduction="none")
    loss = loss * mask.reshape(-1)
    return loss.sum() / mask.sum() if reduction == "mean" else (loss.sum(), mask.sum())


@torch.no_grad()
def gpt2_caption_loss(model, loader, device):
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        s, n = gpt2_token_loss(model, [b.to(device) for b in batch], reduction="sum")
        total, count = total + s.item(), count + n.item()
    return total / count, math.exp(total / count)


@torch.no_grad()
def gpt2_generate_all(model, loader, tokenizer, device, max_length=25):
    model.eval()
    hyps = []
    for emb, _ in loader:
        for ids in model.generate(emb.to(device), tokenizer.eos_token_id, max_length):
            hyps.append(tokenize(tokenizer.decode(ids)))         # evaluated with OUR tokenizer
    return hyps


# ============================================================================ experiment
def run_seed(seed, cfg, data, loaders, make_model, device, fns):
    (train_cap, val_cap, test_cap), (_, val_img, test_img) = loaders
    set_seed(seed)
    model = make_model().to(device)
    if cfg["system"] == "gpt2":
        groups = [{"params": [p for p in model.mapper.parameters()], "lr": cfg["lr"]},
                  {"params": [p for p in model.gpt.parameters() if p.requires_grad],
                   "lr": cfg["lr_gpt2"]}]
        groups = [g for g in groups if g["params"]]
        optimizer = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    else:
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=cfg["lr"], betas=(0.9, 0.98),
                                      weight_decay=cfg["weight_decay"])
    scheduler = make_warmup_cosine_scheduler(optimizer, warmup_epochs=cfg["warmup_epochs"],
                                             epochs=cfg["epochs"])
    val_losses = []

    def val_score_fn(model):
        val_losses.append(fns["loss"](model, val_cap)[0])
        hyps = fns["generate"](model, val_img)
        return tc.caption_metrics(hyps, data["validation"]["captions"],
                                  data["validation"]["labels"])["bleu4"]

    history = train(model, optimizer, fns["train_loss"], train_cap, val_score_fn, cfg["epochs"],
                    scheduler=scheduler, patience=cfg["patience"], grad_clip=cfg["grad_clip"],
                    device=device)
    history["val_loss"] = val_losses
    res = {"seed": seed, "history": history, "train_seconds": sum(history["seconds"])}
    for split, cap, img in (("validation", val_cap, val_img), ("test", test_cap, test_img)):
        loss, ppl = fns["loss"](model, cap)
        hyps = fns["generate"](model, img)
        res[split] = {"loss": loss, "perplexity": ppl,
                      **tc.caption_metrics(hyps, data[split]["captions"], data[split]["labels"])}
        res[f"{split}_hyps"] = hyps
    print(f"seed {seed}: test BLEU-4 {res['test']['bleu4']:.2f} | PPL {res['test']['perplexity']:.2f}"
          f" | class mention {res['test']['class_mention']:.3f} | "
          f"train time {res['train_seconds']:.0f}s")
    return model, res


@torch.no_grad()
def plot_attention_features(model, grid_feats, data, vocab, device, path, indices=(0, 1, 2, 3),
                            max_words=8):
    """Like transformer_caption.plot_attention, for a model on cached 7x7 grid features."""
    model.eval()
    raw = data["test"]["images"][list(indices)]
    ids, attn = model.generate(grid_feats[list(indices)].float().to(device), max_length=max_words,
                               return_attention=True)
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
            a = F.interpolate(attn[r, c].view(1, 1, g, g), size=(64, 64), mode="bilinear",
                              align_corners=False)[0, 0]
            a = (a - a.min()) / (a.max() - a.min() + 1e-8)
            axes[r, c + 1].imshow(img)
            axes[r, c + 1].imshow(a.cpu(), cmap="jet", alpha=0.5)
            axes[r, c + 1].set_title(word, fontsize=8)
        for ax in axes[r]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


DEFAULTS = {
    "system": "resnet", "name": None,
    # Transformer decoder (resnet / clip): same as Q4.1
    "d_model": 256, "n_layers": 3, "n_heads": 4, "d_ff": 1024, "dropout": 0.1, "min_freq": 2,
    # GPT-2 (gpt2)
    "prefix_len": 10, "freeze_gpt2": False, "lr_gpt2": 2e-5,
    # optimization
    "batch_size": 64, "lr": 5e-4, "weight_decay": 0.01, "epochs": 20, "warmup_epochs": 2,
    "patience": 5, "grad_clip": 1.0, "max_gen_len": 25,
    "seeds": [64, 65, 66],
    "no_pretrained_weights": False,          # offline smoke test only (random weights)
}
SYSTEM_DEFAULTS = {"gpt2": {"lr": 2e-4, "epochs": 8, "warmup_epochs": 1, "patience": 3}}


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
            p.add_argument(flag, type=type(v), default=None)   # None: use the system default
    args = vars(p.parse_args())
    assert args["system"] in ("resnet", "clip", "gpt2"), "--system must be resnet, clip or gpt2"
    for k, v in args.items():                 # fill unset options with system/global defaults
        if v is None and k != "name":
            args[k] = SYSTEM_DEFAULTS.get(args["system"], {}).get(k, DEFAULTS[k])
    args["name"] = args["name"] or {"resnet": "ResNet18+Transformer", "clip": "CLIP+Transformer",
                                    "gpt2": "CLIP+GPT2"}[args["system"]]
    return args


def main():
    cfg = parse_args()
    pretrained = not cfg["no_pretrained_weights"]
    device = get_device()
    print(f"Device: {device} | config: {cfg}")
    data = load_coco_dominant10()
    encoder = "resnet18" if cfg["system"] == "resnet" else "clip"
    feats = extract_features(encoder, data, device, pretrained=pretrained)

    if cfg["system"] in ("resnet", "clip"):
        vocab = Vocab(data, min_freq=cfg["min_freq"])
        pad_id = vocab.word2idx["<pad>"]
        loaders = feature_loaders(data, feats, "grid", vocab.encode, pad_id, cfg["batch_size"])
        feat_dim = feats["train"]["grid"].shape[-1]
        make_model = lambda: make_transformer_on_features(vocab, feat_dim, cfg)

        def train_loss(model, batch):
            x, captions = batch
            logits = model(x, captions)
            return F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   captions[:, 1:].reshape(-1), ignore_index=pad_id)
        fns = {"train_loss": train_loss,
               "loss": lambda m, loader: tc.caption_loss(m, loader, pad_id, device),
               "generate": lambda m, loader: tc.generate_all(m, loader, vocab, device,
                                                             cfg["max_gen_len"])}
    else:
        from transformers import GPT2TokenizerFast
        tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
        loaders = gpt2_loaders(data, feats, tokenizer, cfg["batch_size"])
        clip_dim = feats["train"]["pooled"].shape[-1]
        make_model = lambda: ClipCapGPT2(clip_dim, cfg["prefix_len"], freeze_gpt2=cfg["freeze_gpt2"],
                                         pretrained=pretrained)
        fns = {"train_loss": lambda m, batch: gpt2_token_loss(m, batch),
               "loss": lambda m, loader: gpt2_caption_loss(m, loader, device),
               "generate": lambda m, loader: gpt2_generate_all(m, loader, tokenizer, device,
                                                               cfg["max_gen_len"])}

    all_results, model = [], None
    for seed in cfg["seeds"]:
        print(f"\n=== {cfg['name']} | seed {seed} ===")
        model, res = run_seed(seed, cfg, data, loaders, make_model, device, fns)
        all_results.append(res)

    n_trainable = count_parameters(model)
    n_model = sum(p.numel() for p in model.parameters())
    n_encoder = feats["encoder_parameters"]
    summary = {split: {k: tc.mean_std([r[split][k] for r in all_results])
                       for k in all_results[0][split]} for split in ("validation", "test")}
    summary["train_seconds"] = tc.mean_std([r["train_seconds"] for r in all_results])
    summary["seconds_per_epoch"] = tc.mean_std(
        [r["train_seconds"] / len(r["history"]["seconds"]) for r in all_results])
    summary["best_epoch"] = tc.mean_std([r["history"]["best_epoch"] for r in all_results])

    print(f"\nTrainable parameters: {n_trainable:,} | caption model total: {n_model:,} | "
          f"frozen encoder: {n_encoder:,}")
    print("Test (mean +/- std over seeds):")
    for k, v in summary["test"].items():
        print(f"  {k:>14}: {v['mean']:.4f} +/- {v['std']:.4f}")
    print(f"  training time: {summary['train_seconds']['mean']:.0f} +/- "
          f"{summary['train_seconds']['std']:.0f} s ({summary['seconds_per_epoch']['mean']:.1f} "
          f"s/epoch) + feature extraction {feats.get('extraction_seconds', float('nan')):.0f} s")
    if cfg["system"] == "gpt2":
        print("  (perplexity is per GPT-2 BPE token: not comparable with word-level perplexity)")

    out = Path("output/pretrained") / f"{cfg['name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({
        "config": {**cfg, "mode": cfg["system"]}, "device": str(device),
        "trainable_parameters": n_trainable, "total_parameters": n_model + n_encoder,
        "parameters_frozen_encoder": n_encoder,
        "feature_extraction_seconds": feats.get("extraction_seconds"),
        "perplexity_unit": "gpt2-bpe-token" if cfg["system"] == "gpt2" else "word",
        "summary": summary,
        "runs": [{k: v for k, v in r.items() if not k.endswith("_hyps")} for r in all_results],
    }, indent=2, default=str))
    tc.write_examples(out / "examples.txt", all_results[-1], data, indices=range(12))
    (out / "test_captions.json").write_text(json.dumps(
        {f"seed_{r['seed']}": [" ".join(h) for h in r["test_hyps"]] for r in all_results},
        indent=1))
    print(f"Saved results to {out}")
    tc.plot_curves([r["history"] for r in all_results], out / "curves.png")
    if cfg["system"] in ("resnet", "clip"):
        plot_attention_features(model, feats["test"]["grid"], data, vocab, device,
                                out / "attention.png")
    print(f"Saved figures to {out}")


if __name__ == "__main__":
    main()
