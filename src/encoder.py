import regex as re
import os

#### BPE Helper Functions ####

def get_stats(ids):
    """
    Given a list of integers, return a dictionary of counts of consecutive pairs.
    Example: [1, 2, 3, 1, 2] -> {(1, 2): 2, (2, 3): 1, (3, 1): 1}
    """
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge(ids, pair, idx):
    """
    In a list of integers (ids), replace all consecutive occurrences
    of pair with the new integer token idx.
    Example: ids=[1, 2, 3, 1, 2], pair=(1, 2), idx=4 -> [4, 3, 4]
    """
    newids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids

#### BPE Encoder Class ####

class Encoder:
    """
    Encoder class for BPE tokenization.
    """
    def __init__(self, model_path='model/encoder.json', vocab_path='model/vocab.bpe'):
        self.pat = re.compile(
            r"""
            [\p{Devanagari}]+                     # Devanagari letters/marks/diacritics
            | [०-९]{1,3}                          # Devanagari digits, up to 3 in sequence
            # | [^\s\p{Devanagari}०-९a-zA-Z0-9]+    # Non-space, non-Devanagari, non-English characters
            | [।]                                 # Hindi danda (end of sentence)
            | \s*[\r\n]                           # Line breaks and whitespaces
            | \s+(?!\S)                           # Isolated spaces
            | \s+                                 # Any remaining spaces
            """,
            re.VERBOSE
        )
        self.merges = {}
        self.vocab = {}
        if os.path.exists(model_path):
            self.load_model(model_path, vocab_path)

    def load_model(self, model_path, vocab_path):
        """
        Loads the BPE model from a file.
        """
        import json
        with open(model_path, 'r') as f:
            merges_json = json.load(f)
            self.merges = {tuple(map(int, k.split(','))): v for k, v in merges_json.items()}

        with open(vocab_path, 'r', encoding="utf-8") as f:
            for line in f:
                stripped_line = line.strip()
                if not stripped_line:
                    continue # Skip empty lines
                try:
                    idx_str, token_str = stripped_line.split(' ', 1)
                    idx = int(idx_str)
                    self.vocab[idx] = token_str.encode('utf-8')
                except ValueError:
                    # Handles the case where a line might be just a number (eg, for a space token)
                    try:
                        idx = int(stripped_line)
                        self.vocab[idx] = b' '
                    except ValueError:
                        # Else we may have a problem with the vocab file format
                        # print(f"Warning: Could not parse line in vocab file: {stripped_line}")
                        continue
        
        # Add any missing byte-level tokens
        for i in range(256):
            if i not in self.vocab:
                self.vocab[i] = bytes([i])

    def encode(self, text):
        """
        Encodes a string into a list of token ids.
        """
        text_chunks = re.findall(self.pat, text)
        tokens = []
        for chunk in text_chunks:
            chunk_bytes = chunk.encode("utf-8")
            tokens.extend(list(chunk_bytes))
        
        ids = list(map(int, tokens))

        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float('inf')))
            if pair not in self.merges:
                break
            idx = self.merges[pair]
            ids = merge(ids, pair, idx)
        
        return ids

    def decode(self, ids):
        """
        Decodes a list of token ids into a string.
        """
        tokens = b"".join(self.vocab[idx] for idx in ids)
        text = tokens.decode("utf-8", errors="replace")
        return text

if __name__ == '__main__':
    # Test the encoder
    encoder = Encoder()
    text = "यह एक परीक्षण वाक्य है।"
    encoded = encoder.encode(text)
    decoded = encoder.decode(encoded)
    print(f"Original: {text}")
    print(f"Encoded: {encoded}")
    print(f"Decoded: {decoded}")
    
    # Verify round-trip
    # assert decoded == text
    # print("Round-trip test passed!")