# deeplearning
Deep Learning Project

## Part 4.1 — Transformer captioner (`src/transformer_caption.py`)

CNN encoder plus a small GPT-2-style Transformer decoder written by hand.
A `--mode prefix` variant prepends the visual tokens to the caption instead of using
cross-attention.

Run from `src/`:

```
python transformer_caption.py                                   # 3 seeds (64 65 66), cross-attention
python transformer_caption.py --seeds 64 --epochs 5             # quick test
python transformer_caption.py --pretrained-cnn ../saves/CNN_best_3seeds/model.pt --freeze-encoder
python transformer_caption.py --mode prefix
python transformer_caption.py --view output/transformer/<run>   # redraw attention maps
```

Each run writes `output/transformer/<name>_<mode>_<timestamp>/` with `results.json`
(config, #parameters, training time, val/test BLEU-4, perplexity, class mention, distinct-1/2,
mean ± std over seeds), `curves.png`, `examples.txt`, `attention.png` and `model.pt`.
`python transformer_caption.py --help` lists all hyperparameters.

## Part 4.2 — Pretrained models

Needs `pip install transformers` and internet access (weights from torchvision / Hugging Face).
Frozen encoder features are computed once and cached in `data/features_<encoder>.pt`.

```bash
cd src
python pretrained_caption.py --system resnet   # ImageNet ResNet-18 (frozen) + our Transformer decoder
python pretrained_caption.py --system clip     # CLIP ViT-B/32 (frozen) + our Transformer decoder
python pretrained_caption.py --system gpt2     # CLIP embedding -> prefix -> GPT-2 fine-tuned (ClipCap)
python compare_captioners.py --rnn results/cnn_gru --transformer output/transformer/<run> output/pretrained/*