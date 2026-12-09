from vocab import Vocab, tokenize, compute_text_stats
from classify import CNN, load_classification_data
from data import caption_loaders, image_loaders, channel_stats
from train import train, get_device, set_seed
from torch import device, nn

class ImageCaptioner(nn.Module):
    def __init__(self, cnn_model, vocab_size, pad_id, bos_id, eos_id, embed_dim=128, hidden_dim=256, droupout=0.2):
        super().__init__()
        feat_dim = cnn_model.net[-1].in_features

        # Parameters to .self
        cnn_model.net[-1] = nn.Identity()  # Remove the last layer of the CNN
        self.encoder = cnn_model
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.droupout = nn.Dropout(droupout)

        # Structure of the RNN decoder
        self.init_h = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.Tanh() # Experimentar ReLU
        )
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx = pad_id)
        self.rnn = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, images, captions):
        encoding = self.encoder(images)
        h0 = self.init_h(encoding).unsqueeze(0)  # Initial hidden state for the RNN (unsqueeze for 1 layer only)
        

    def generate(self, images, max_length):


def caption_evaluation():
    # Bleu4 and perplexity

def training():
    # Training loop for the image captioning model

def validation():
    # Validation loop for the image captioning model

def testing():


if __name__ == "__main__":
