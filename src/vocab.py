import string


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
        for image_captions in data:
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
                

    def vocab_fill_empty(self, word, freq):
        idx = len(self.word2idx)
        self.word2idx[word] = idx
        self.idx2word[idx] = word
        self.word_freq[word] = freq

def tokenize(str):
    # Tokenizes the data
    sentence = str.lower()
    for p in string.punctuation:
        sentence = sentence.replace(p, f" {p} ")

    return sentence.split()

def compute_text_stats(vocab, data):
    # Computes the text statistics
    size = len(vocab)

    return stats