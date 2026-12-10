import torch
import torch.nn.functional as F
import math
import sys

from vocab import Vocab, tokenize, compute_text_stats
from classify import CNN, load_classification_data
from data import caption_loaders, image_loaders, channel_stats
from train import train, get_device, set_seed
from torch import device, nn 
from metrics import bleu4, class_mention_accuracy, distinct_ngrams
from load_data import CLASSES, load_coco_dominant10

class ImageCaptioner(nn.Module):
    def __init__(self, cnn_model, vocab_size, pad_id, bos_id, eos_id, embed_dim=128, hidden_dim=256, droupout=0.2, rnn_type='gru'):
        super().__init__()
        feat_dim = cnn_model.net[-1].in_features

        # Parameters to .self
        cnn_model.net[-1] = nn.Identity()  # Remove the last layer of the CNN
        self.encoder = cnn_model
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.droupout = nn.Dropout(droupout)
        self.rnn_type = rnn_type

        # Structure of the RNN decoder
        self.init_h = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.Tanh() # Experimentar ReLU
        )
        # Embedding layer for the captions
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx = pad_id)

        # Allowing for both the GRU and LSTM architectures
        if rnn_type == 'gru':
            self.rnn = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        elif rnn_type == "lstm":
            self.init_c = self.init_h  # Same initiialization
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
            c = self.init_h(encoding).unsqueeze(0)

        for _ in range(max_length):
            cur_emb = self.embedding(cur_token)
              
            if self.rnn_type == "gru":
                rnn_out, h = self.rnn(cur_emb, h)
            elif self.rnn_type == "lstm":
                c = self.init_c(encoding).unsqueeze(0)  # Initial cell state
                rnn_out, (h, c) = self.rnn(cur_emb, (h, c))
            logits = self.fc_out(rnn_out.squeeze(1)) # probs in each vocab word
            next_token = logits.argmax(dim=-1) # most probable vocab word
            generated.append(next_token)
            cur_token = next_token.unsqueeze(1)

        return torch.stack(generated, dim=1) # Stacking all token tensors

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
        total_loss += loss.item
        total_tokens += (targets != pad_id).sum().item() # Sums the n of tokens, NOT the values(hence item())

    ppl = math.exp(total_loss / total_tokens)

    # Generation of the captions
    hypotheses = []
    for images, _ in img_loader:
        images = images.to(device)
        pred_sentences = model.generate(images, max_length=max_length)  # (B, gen_len)
        for sentence in pred_sentences:
            hypotheses.append(tokenize(vocab.decode(pred_sentences))) # Assures the words are known

    # Tokenizing the five reference sentences and computing the metrics
    references = [[tokenize(ref) for ref in img_refs] for img_refs in raw_references]
    b4 = bleu4(hypotheses, references)
    cma = class_mention_accuracy(hypotheses, gold_labels)
    d1 = distinct_ngrams(hypotheses, 1)
    d2 = distinct_ngrams(hypotheses, 2)

    return {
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

    # Building the vocabulary with the training datasets
    vocab = Vocab(data["train"]["captions"], min_freq=min_freq)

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

    # Measures BLEU4 on the validation set
    def val_score_fn(model):
        metrics = caption_evaluation(
            model, val_cap, val_img,
            data["val"]["captions"], data["val"]["labels"],
            vocab, device,
        )
        return metrics["bleu4"]
    
    # Training the model
    history = train(
        model, optimizer, loss_fn, train_cap, val_score_fn,
        epochs=epochs, patience=patience, grad_clip=grad_clip, device=device
    )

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

def show_examples(hypotheses, raw_references, gold_labels, indices=range(5)):
    for i in indices:
        class_name = CLASSES[gold_labels[i]]
        pred_str = " ".join(hypotheses[i])
        print(f"\n--- Exemplo {i} (Classe real: {class_name}) ---")
        print(f"Gerada : {pred_str}")
        print(f"Ref 1  : {raw_references[i][0]}")
        print(f"Ref 2  : {raw_references[i][1]}") 

if __name__ == "__main__":
    set_seed(42)
    device = get_device()
    data, vocab, cap_loaders, img_loaders = load_captioning_data(batch_size=64, min_freq=2)

    selected = set(sys.argv[1:])
    if "CNN" == selected:
        model = load_model ????


    ImageCaptioner(cnn, len(vocab), vocab.word2idx["<pad>"], vocab.word2idx["<bos>"], vocab.word2idx["<eos>"], rnn_type=...)
    names = {"CNN", "pre_CNN"}
    run_caption_experiment(name, model, optimizer, data, vocab, cap_loaders, img_loaders,
                           epochs=20, patience=5, grad_clip=1.0, device=None)
