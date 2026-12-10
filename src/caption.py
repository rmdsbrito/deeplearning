import torch

from vocab import Vocab, tokenize, compute_text_stats
from classify import CNN, load_classification_data
from data import caption_loaders, image_loaders, channel_stats
from train import train, get_device, set_seed
from torch import device, nn 
from metrics import bleu4, class_mention_accuracy, distinct_ngrams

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

    # 1. Perplexidade (sobre cap_loader com teacher forcing)
    total_loss = 0.0
    total_tokens = 0
    for images, captions in cap_loader:
        images, captions = images.to(device), captions.to(device)
        logits = model(images, captions)          # (B, T-1, V)
        targets = captions[:, 1:]                 # (B, T-1)
        # Calcula F.cross_entropy(..., ignore_index=pad_id, reduction="sum")
        # Soma ao total_loss e soma (targets != pad_id).sum().item() ao total_tokens
        ...
    ppl = math.exp(total_loss / total_tokens)

    # 2. Geração de legendas (sobre img_loader, 1 por imagem)
    hypotheses = []
    for images, _ in img_loader:
        images = images.to(device)
        pred_ids = model.generate(images, max_length=max_length)  # (B, gen_len)
        # Converte cada linha de pred_ids em tokens: tokenize(vocab.decode(seq))
        # Adiciona cada lista de tokens a `hypotheses`
        ...

    # 3. Tokenizar as 5 referências por imagem e chamar as métricas do metrics.py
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
        "hypotheses": hypotheses,  # útil para imprimires exemplos no final!
    }

def training():
    # Training loop for the image captioning model

def validation():
    # Validation loop for the image captioning model

def testing():


if __name__ == "__main__":
