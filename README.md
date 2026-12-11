# Deep Learning Project

## Part 2: Image Classification and Inductive Bias (`src/classify.py`, `src/inductive_bias.py`)

Logistic regression, MLP and CNN classifiers trained on the 10-class COCO subset across 3 seeds (`64`, `65`, `66`), followed by experiments on the models' inductive biases using shifted and pixel-permuted images.

Run from `src/`:

```bash
python classify.py                               # Train & evaluate all 3 models (3 seeds each)
python classify.py mlp                           # Train specific model(s): logreg, mlp, cnn

python inductive_bias.py                         # MLP: weight viz, shift robustness and pixel permutation
python inductive_bias.py viz --ckpt output/classify/<mlp-run>/model.pt         # Save MLP first-layer weights
python inductive_bias.py viz --logreg-ckpt output/classify/<logreg-run>/model.pt  # Save class templates
python inductive_bias.py shift --model cnn       # CNN accuracy under shifts
python inductive_bias.py perm --model cnn        # Retrain CNN on a fixed pixel permutation
python inductive_bias.py shift --ckpt output/classify/<cnn-run>/model.pt --shifts 0 2 4 8 16
```

Each `classify.py` run writes `output/classify/<name>_<timestamp>/` with `results.json`, `plot.png` and `model.pt`. `inductive_bias.py` writes figures and `shift_results.json` to `output/inductive_bias/<model>/`. Run `python inductive_bias.py --help` to list all options.

---

## Part 3: Image Captioning with an RNN Decoder (`src/caption.py`)

CNN or MLP image encoders paired with a GRU or LSTM decoder trained across 3 seeds (`64`, `65`, `66`), plus beam search evaluation ($B \in \{1, 3, 5\}$) and qualitative grid plotting.

Run from `src/`:

```bash
python caption.py                               # Train & evaluate all 5 models (3 seeds each)
python caption.py cnn_gru cnn_lstm              # Train specific model(s): cnn_gru, cnn_lstm, mlp_gru, mlp_gru_frozen, cnn_gru_frozen
python caption.py --beam cnn_gru                # Run beam search evaluation (Q3.4) on saved checkpoint (defaults to cnn_gru)
python caption.py --plot cnn_gru                # Generate qualitative examples grid figure
```

Each run writes `results/<model_key>/` with `model_seed64.pt`, `model_seed65.pt`, `model_seed66.pt`, `results.json` (and `beam_results.json` when using `--beam`).

---

## Part 4: Transformers and Pretrained Models

### 4.1 Transformer Captioner (`src/transformer_caption.py`)

CNN encoder paired with a custom GPT-2-style Transformer decoder. Passing `--mode prefix` prepends the visual tokens directly to the caption sequence instead of using cross-attention.

Run from `src/`:

```bash
python transformer_caption.py                                   # 3 seeds (64, 65, 66), cross-attention
python transformer_caption.py --seeds 64 --epochs 5             # Quick test run
python transformer_caption.py --pretrained-cnn ../saves/CNN_best_3seeds/model.pt --freeze-encoder
python transformer_caption.py --mode prefix                     # Prefix-conditioning variant
python transformer_caption.py --view output/transformer/<run>   # Redraw attention maps
```

Each run writes `output/transformer/<name>_<mode>_<timestamp>/` with `results.json`, `curves.png`, `examples.txt`, `attention.png`, and `model.pt`. Run `python transformer_caption.py --help` to list all hyperparameters.

### 4.2 Pretrained Models (`src/pretrained_caption.py`, `src/compare_captioners.py`)

Requires `pip install transformers` and internet access to download pretrained weights from `torchvision` and Hugging Face. Frozen encoder features are computed once and cached in `data/features_<encoder>.pt`.

Run from `src/`:

```bash
python pretrained_caption.py --system resnet   # ImageNet ResNet-18 (frozen) + custom Transformer decoder
python pretrained_caption.py --system clip     # CLIP ViT-B/32 (frozen) + custom Transformer decoder
python pretrained_caption.py --system gpt2     # CLIP embedding -> prefix -> fine-tuned GPT-2 (ClipCap)
python compare_captioners.py --rnn results/cnn_gru --transformer output/transformer/<run> output/pretrained/*
```