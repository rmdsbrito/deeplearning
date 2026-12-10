import string
import torch


class Vocab:
    def __init__(self, data, min_freq=2): 
        # Initializes the vocabulary

        self.word2idx = {} # Maps words to indexes
        self.idx2word = {} # Maps indexes to words
        self.word_freq = {} # Keeps the frequency of each word

        # Add special tokens
        special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]
        for token in special_tokens:
            self.vocab_fill_empty(token, freq=1)

        self.build_vocab(data, min_freq=min_freq)
        
    def build_vocab(self, data, min_freq=2):
        # Builds the vocabulary from the data

        words = {}
        freqs = {}
        for image_captions in data["train"]["captions"]:
            for sentence in image_captions:
                for word in tokenize(sentence):
                    if word not in words:
                        words[word] = len(words)
                        freqs[word] = 1
                    else:
                        freqs[word] += 1

        for word in words:
            if freqs[word] >= min_freq and word not in self.word2idx:
                self.vocab_fill_empty(word, freq=freqs[word])
                

    def vocab_fill_empty(self, word, freq): # Fills the vocabulary with a word and its frequency
        idx = len(self.word2idx)
        self.word2idx[word] = idx
        self.idx2word[idx] = word
        self.word_freq[word] = freq

    def __len__(self): # Defining the length property of the vocabulary
        return len(self.word2idx)

    def encode(self, caption): # Fixed encoding for the various tokens
        tokens = tokenize(caption)
        encoded_caption = [self.word2idx["<bos>"]]
        for token in tokens:
            if token in self.word2idx:
                encoded_caption.append(self.word2idx[token])
            else:
                encoded_caption.append(self.word2idx["<unk>"])
        encoded_caption.append(self.word2idx["<eos>"])

        return encoded_caption

    def decode(self, caption_idxs): #Fixed decoding for the various tokens
        caption = []
        for idx in caption_idxs:
            word = self.idx2word[int(idx)] # Assuring it is an integer
            if word == "<eos>":
                break
            if word not in ["<pad>", "<bos>"]:
                caption.append(word)

        return " ".join(caption)
    

def tokenize(str):
        # Tokenizes the data
        sentence = str.lower()
        for p in string.punctuation:
            sentence = sentence.replace(p, f" {p} ")

        return sentence.split()

def compute_text_stats(vocab, data):
    # Computes the vocabulary statistics
    lengths = []
    total_tokens = 0
    unk_tokens = 0
    for image_captions in data["validation"]["captions"]:
        for sentence in image_captions:
            tokens = tokenize(sentence)
            lengths.append(len(tokens))
            for word in tokens:
                total_tokens += 1
                if word not in vocab.word2idx:
                    unk_tokens += 1

    if total_tokens > 0: # Calculating the fraction of unkwnown tokens in the validation set
        unk_fraction = unk_tokens / total_tokens
    else:
        unk_fraction = 0

    # Length metrics
    lengths = torch.tensor(lengths, dtype=torch.float)
    length_vocab = len(vocab)
    mean_length = lengths.mean()
    std_length = lengths.std()
    max_length = lengths.max()
    min_length = lengths.min()
    median_length, p95_length = torch.quantile(lengths, torch.tensor([0.5, 0.95]))

    return {"total_tokens": total_tokens, "unk_tokens": unk_tokens, "unk_fraction": unk_fraction, "length_vocab": length_vocab,
            "mean_length": mean_length.item(), "std_length": std_length.item(), "max_length": max_length.item(), 
            "min_length": min_length.item(), "median_length": median_length.item(), "p95_length": p95_length.item()}



if __name__ == "__main__": # meant for testing of the vocab class, encoder and decoder and statistics calculation
    from data import caption_loaders, channel_stats
    from load_data import load_coco_dominant10

    # Loading the data
    data = load_coco_dominant10()

    # Building the vocab and testing the encode -> decode protocol
    vocab = Vocab(data, min_freq=2)
    sample_caption = data["train"]["captions"][0][0]
    encoded = vocab.encode(sample_caption)
    decoded = vocab.decode(encoded)
    print("Original:", sample_caption)
    print("Encoded :", encoded)
    print("Decoded :", decoded)

    # Printing statistics about the vocab and validation set
    stats = compute_text_stats(vocab, data)
    for k, v in stats.items():
        print(f"{k}: {v}")

    # Integrating with the DataLoader and PadCollate
    img_mean, img_std = channel_stats(data["train"]["images"])
    train_loader, val_loader, test_loader = caption_loaders(
        data, vocab.encode, vocab.word2idx["<pad>"], batch_size=64, mean=img_mean, std=img_std
    )   
    images, captions = next(iter(train_loader))
    print("Batch images shape  :", images.shape)   
    print("Batch captions shape:", captions.shape)