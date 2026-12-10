import torch
import torch.nn.functional as F
import math
import sys

from vocab import Vocab, tokenize, compute_text_stats
from classify import EXPERIMENTS, CNN, MLP, load_classification_data
from data import caption_loaders, image_loaders, channel_stats
from train import train, get_device, set_seed, count_parameters
from torch import device, nn 
from metrics import bleu4, class_mention_accuracy, distinct_ngrams
from load_data import CLASSES, load_coco_dominant10
import os
from caption_utils import save_run_results, get_pretrained_encoder, evaluate_beam_search, plot_examples_grid

class ImageCaptioner(nn.Module):
    def __init__(self, cnn_model, vocab_size, pad_id, bos_id, eos_id, embed_dim=128, hidden_dim=256, droupout=0.2, rnn_type='gru', freeze_encoder=False):
        super().__init__()
        feat_dim = cnn_model.net[-1].in_features

        # Parameters to self
        cnn_model.net[-1] = nn.Identity()
        self.encoder = cnn_model
        self.freeze_encoder = freeze_encoder

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.droupout = nn.Dropout(droupout)
        self.rnn_type = rnn_type

        # Structure of the RNN decoder
        self.init_h = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.Tanh() 
        )
        # Embedding layer for the captions
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx = pad_id)

        # Allowing for both the GRU and LSTM architectures
        if rnn_type == 'gru':
            self.rnn = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        elif rnn_type == "lstm":
            self.init_c = nn.Sequential(
                nn.Linear(feat_dim, hidden_dim),
                nn.Tanh() 
            )
            self.rnn = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        else:
            raise ValueError(f"Unknown rnn_type: {rnn_type}")

        # Output layer
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, images, captions):
        encoding = self.encoder(images)
        emb = self.embedding(captions[:, :-1])
        emb = self.droupout(emb)
        if self.rnn_type == "gru":
            h0 = self.init_h(encoding).unsqueeze(0)  # Initial hidden state for the RNN (unsqueeze for 1 layer only)
            rnn_out, _ = self.rnn(emb, h0)
        elif self.rnn_type == "lstm":    
            h0 = self.init_h(encoding).unsqueeze(0)  # Initial hidden state for the RNN (unsqueeze for 1 layer only)
            c0 = self.init_c(encoding).unsqueeze(0)  # Initial cell state for the RNN (unsqueeze for 1 layer only)
            rnn_out, _ = self.rnn(emb, (h0, c0))
        output = self.fc_out(self.droupout(rnn_out))

        return output

    @torch.no_grad()
    def generate(self, images, max_length):
        encoding = self.encoder(images)
               
        cur_token = torch.full((images.size(0), 1), self.bos_id, dtype=torch.long, device=images.device)  # Start with <bos>
        generated = []

        h = self.init_h(encoding).unsqueeze(0)
        if self.rnn_type == 'lstm':
            c = self.init_c(encoding).unsqueeze(0)

        for _ in range(max_length):
            cur_emb = self.embedding(cur_token)   
            if self.rnn_type == "gru":
                rnn_out, h = self.rnn(cur_emb, h)
            elif self.rnn_type == "lstm":
                rnn_out, (h, c) = self.rnn(cur_emb, (h, c))
            logits = self.fc_out(rnn_out.squeeze(1)) # probs in each vocab word
            next_token = logits.argmax(dim=-1) # most probable vocab word
            generated.append(next_token)
            cur_token = next_token.unsqueeze(1)

        return torch.stack(generated, dim=1) # Stacking all token tensors

    @torch.no_grad()
    def beam_search(self, images, max_length=25, beam_width=3, length_norm=True, alpha=0.7):
        def score_fn(log_prob, length):
            eff_len = max(1, length - 1)  # não conta o <bos>
            return log_prob / (eff_len ** alpha) if length_norm else log_prob

        encoding = self.encoder(images)
        results = []

        for i in range(images.size(0)):
            h0 = self.init_h(encoding[i:i+1]).unsqueeze(0)
            c0 = self.init_c(encoding[i:i+1]).unsqueeze(0) if self.rnn_type == "lstm" else None

            beams = [(0.0, [self.bos_id], h0, c0)]
            completed = []

            for _ in range(max_length):
                if not beams:
                    break

                candidates = []
                for log_prob, tokens, h, c in beams:
                    cur_token = torch.tensor([[tokens[-1]]], dtype=torch.long, device=images.device)
                    cur_emb = self.embedding(cur_token)
                    if self.rnn_type == "gru":
                        rnn_out, next_h = self.rnn(cur_emb, h)
                        next_c = None
                    else:
                        rnn_out, (next_h, next_c) = self.rnn(cur_emb, (h, c))

                    logits = self.fc_out(rnn_out.squeeze(1))
                    log_probs = F.log_softmax(logits, dim=-1).squeeze(0)
                    top_log_probs, top_ids = torch.topk(log_probs, beam_width) # returns the beam_width most probable tokens and their prob

                    for lp, tok_id in zip(top_log_probs.tolist(), top_ids.tolist()): # lp to prob and tok_id to the token id
                        candidates.append((log_prob + lp, tokens + [tok_id], next_h, next_c))
                candidates.sort(key=lambda x: score_fn(x[0], len(x[1])), reverse=True)
                new_beams = []
                for candidate in candidates[:beam_width]:
                    candidate_tokens = candidate[1] # token place in beams
                    if candidate_tokens[-1] == self.eos_id:
                        completed.append(candidate) # <eos>
                    else:
                        new_beams.append(candidate)
                beams = new_beams

            # Stops the generation
            pool = completed if completed else beams # if no sentence got to <eos>
            best_candidate = max(pool, key = lambda x: score_fn(x[0], len(x[1])))
            best_tokens = best_candidate[1]
            results.append(torch.tensor(best_tokens[1:], dtype=torch.long)) # removes <bos>

        return results




            

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

@torch.no_grad()
def caption_evaluation(model, cap_loader, img_loader, raw_references, gold_labels, vocab, device, max_length=25):
    model.eval()
    pad_id = vocab.word2idx["<pad>"]

    # Perplexity calculation
    total_loss = 0.0
    total_tokens = 0
    for images, captions in cap_loader:
        images, captions = images.to(device), captions.to(device)
        logits = model(images, captions)          # (B, T-1, V)
        targets = captions[:, 1:]                 # (B, T-1)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=pad_id,
            reduction="sum",
        )
        total_loss += loss.item()
        total_tokens += (targets != pad_id).sum().item() # Sums the n of tokens, NOT the values(hence item())

    ppl = math.exp(total_loss / total_tokens)

    # Generation of the captions
    hypotheses = []
    for images, _ in img_loader:
        images = images.to(device)
        pred_sentences = model.generate(images, max_length=max_length)  # (B, gen_len)
        for sentence in pred_sentences:
            hypotheses.append(tokenize(vocab.decode(sentence))) # Assures the words are known

    # Tokenizing the five reference sentences and computing the metrics
    references = [[tokenize(ref) for ref in img_refs] for img_refs in raw_references]
    b4 = bleu4(hypotheses, references)
    cma = class_mention_accuracy(hypotheses, gold_labels)
    d1 = distinct_ngrams(hypotheses, 1)
    d2 = distinct_ngrams(hypotheses, 2)

    return {
        "val_loss": total_loss / total_tokens,
        "perplexity": ppl,
        "bleu4": b4,
        "class_mention": cma,
        "distinct_1": d1,
        "distinct_2": d2,
        "hypotheses": hypotheses, 
    }

def load_captioning_data(batch_size=64, min_freq=2):
    # Loading the dataset
    data = load_coco_dominant10()
    # Calculating the mean and std of the dataset
    mean, std = channel_stats(data["train"]["images"])

    # Building the vocabulary with the dataset (only training)
    vocab = Vocab(data, min_freq=min_freq)

    # Building the caption and image datasets
    cap_loaders = caption_loaders(data, vocab.encode, vocab.word2idx["<pad>"], batch_size, mean=mean, std=std, flip=False)
    img_loaders = image_loaders(data, batch_size, mean, std, flip=False)

    return data, vocab, cap_loaders, img_loaders

def run_caption_experiment(name, model, optimizer, data, vocab, cap_loaders, img_loaders,
                           epochs=20, patience=5, grad_clip=1.0, device=None):
    device = device or get_device()
    train_cap, val_cap, test_cap = cap_loaders
    _, val_img, test_img = img_loaders
    pad_id = vocab.word2idx["<pad>"]

    # Defining loss_fn necessary for the train() function
    def loss_fn(model, batch):
        images, captions = batch
        logits = model(images, captions)          
        targets = captions[:, 1:]             
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=pad_id,
        )

    # Measures BLEU4, the perplexity and the validation loss
    val_losses, val_ppls = [], []
    def val_score_fn(model):
        metrics = caption_evaluation(
            model, val_cap, val_img,
            data["validation"]["captions"], data["validation"]["labels"],
            vocab, device,
        )
        val_losses.append(metrics["val_loss"])
        val_ppls.append(metrics["perplexity"])
        return metrics["bleu4"]
    
    # Training the model
    history = train(
        model, optimizer, loss_fn, train_cap, val_score_fn,
        epochs=epochs, patience=patience, grad_clip=grad_clip, device=device
    )

    history["val_loss"] = val_losses
    history["val_ppl"] = val_ppls
    history["train_ppl"] = [math.exp(l) for l in history["train_loss"]]

    # Evaluating the model on the test set
    test_metrics = caption_evaluation(
        model, test_cap, test_img,
        data["test"]["captions"], data["test"]["labels"],
        vocab, device
    )
    print(f"[{name}] Test PPL: {test_metrics['perplexity']:.2f} | "
          f"BLEU-4: {test_metrics['bleu4']:.2f} | "
          f"Class Mention: {test_metrics['class_mention']:.3f} | "
          f"Distinct-1/2: {test_metrics['distinct_1']} / {test_metrics['distinct_2']}")
    
    return history, test_metrics   

def show_examples(hypotheses, raw_references, gold_labels, indices=range(10)):
    lines = []
    for i in indices:
        class_name = CLASSES[gold_labels[i]]
        pred_str = " ".join(hypotheses[i])
        block = (
            f"\n--- Exemplo {i} (Classe real: {class_name}) ---\n"
            f"Gerada : {pred_str}\n"
            f"Ref 1  : {raw_references[i][0]}\n"
            f"Ref 2  : {raw_references[i][1]}"
        )
        print(block)
        lines.append(block)
    return "\n".join(lines)


# Models to run in the console: The first "" is the name to be inserted 
MODELS = {
    "cnn_gru": {
        "name": "CNN + GRU (Joint)",
        "make_model": lambda vocab, seed, device: ImageCaptioner(
            CNN(dropout=0.1), len(vocab),
            vocab.word2idx["<pad>"], vocab.word2idx["<bos>"], vocab.word2idx["<eos>"],
            rnn_type="gru",
        ),
        "make_optimizer": lambda m: torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4),
        "epochs": 25,
        "patience": 5,
        "seeds": (64, 65, 66),
    },
    "cnn_lstm": {
        "name": "CNN + LSTM (Joint)",
        "make_model": lambda vocab, seed, device: ImageCaptioner(
            CNN(dropout=0.1), len(vocab),
            vocab.word2idx["<pad>"], vocab.word2idx["<bos>"], vocab.word2idx["<eos>"],
            rnn_type="lstm",
        ),
        "make_optimizer": lambda m: torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4),
        "epochs": 25,
        "patience": 5,
        "seeds": (64, 65, 66),
    },
    "mlp_gru": {
        "name": "MLP + GRU (Joint)",
        "make_model": lambda vocab, seed, device: ImageCaptioner(
            MLP([3 * 64**2, 256, 256, 10], activation=nn.ReLU, dropout=0.2), len(vocab),
            vocab.word2idx["<pad>"], vocab.word2idx["<bos>"], vocab.word2idx["<eos>"],
            rnn_type="gru",
        ),
        "make_optimizer": lambda m: torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4),
        "epochs": 25,
        "patience": 5,
        "seeds": (64, 65, 66),
    },
    "mlp_gru_frozen": {
        "name": "MLP + GRU (Frozen Pretrained)",
        "make_model": lambda vocab, seed, device: ImageCaptioner(
            get_pretrained_encoder("mlp", seed, device), len(vocab),
            vocab.word2idx["<pad>"], vocab.word2idx["<bos>"], vocab.word2idx["<eos>"],
            rnn_type="gru", freeze_encoder=True,
        ),
        "make_optimizer": lambda m: torch.optim.AdamW(
            filter(lambda p: p.requires_grad, m.parameters()), lr=1e-3, weight_decay=1e-4
        ),
        "epochs": 25,
        "patience": 5,
        "seeds": (64, 65, 66),
    },
    "cnn_gru_frozen": {
        "name": "CNN + GRU (Frozen Pretrained)",
        "make_model": lambda vocab, seed, device: ImageCaptioner(
            get_pretrained_encoder("cnn", seed, device), len(vocab),
            vocab.word2idx["<pad>"], vocab.word2idx["<bos>"], vocab.word2idx["<eos>"],
            rnn_type="gru", freeze_encoder=True,
        ),
        "make_optimizer": lambda m: torch.optim.AdamW(
            filter(lambda p: p.requires_grad, m.parameters()), lr=1e-3, weight_decay=1e-4
        ),
        "epochs": 25,
        "patience": 5,
        "seeds": (64, 65, 66),
    },
}

if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--plot": # Run with python src/caption.py --plot cnn_gru
        from caption_utils import plot_examples_grid
        plot_examples_grid(sys.argv[2])
        sys.exit(0)

    device = get_device()
    data, vocab, cap_loaders, img_loaders = load_captioning_data(batch_size=64, min_freq=2)

    if "--beam" in sys.argv:
            key = sys.argv[2] if len(sys.argv) > 2 else "cnn_gru"
            evaluate_beam_search(key, MODELS[key], data, vocab, img_loaders, show_examples, device)
            sys.exit(0)
            
    # Model Selection
    selected = set(sys.argv[1:]) or set(MODELS.keys())
    for key, cfg in MODELS.items():
        if key not in selected:
            continue

        # Vectors for storing the data for plots
        histories = []
        all_test_metrics = []
        examples_text = ""

        # Configuration of the chosen model
        for seed in cfg["seeds"]:
            set_seed(seed)
            model = cfg["make_model"](vocab, seed, device)
            optimizer = cfg["make_optimizer"](model)

            #Training, Validation and Testing
            history, test_metrics = run_caption_experiment(
                f"{cfg['name']} (seed {seed})", model, optimizer, data, vocab, cap_loaders, 
                img_loaders, cfg["epochs"], cfg["patience"], grad_clip=1.0, device = device
            )
            test_metrics["num_parameters"] = count_parameters(model)

            # Guarda os pesos treinados para usar depois no Beam Search (Q3.4)
            exp_dir = os.path.join("results", key)
            os.makedirs(exp_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(exp_dir, f"model_seed{seed}.pt"))

            histories.append(history)
            all_test_metrics.append(test_metrics)

            if seed == cfg["seeds"][0]:
                examples_text = show_examples(
                    test_metrics["hypotheses"], data["test"]["captions"], data["test"]["labels"]
                )

        save_run_results(key, cfg, histories, all_test_metrics, examples_text)