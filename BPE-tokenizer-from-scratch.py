'''
BPE Tokenizer from scratch.
Any tokenizer needs these methods:
    - fit: learn the vocabulary from the training data
    - encode: turn text into a list of token ids
    - decode: turn a list of token ids back into text

BPE works on bytes. It repeatedly finds the most frequent pair of adjacent
token ids and replaces it with a new id, so we also need a method to count pairs.
'''

import urllib.request
from collections import Counter

DATA_URL = "https://raw.githubusercontent.com/karpathy/minbpe/master/tests/taylorswift.txt"


class BPETokenizer:
    def __init__(self):
        '''
        vocab: dict mapping a token id to its bytes, starts with the 256 single bytes
        merges: dict mapping a pair of token ids to the new id it was merged into
        '''

        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        self.merges = {}

    def get_most_frequent_pairs(self, ids):
        '''
        Takes a list of token ids and returns a Counter of every adjacent pair of ids
        with the number of times it occurs.
        '''

        return Counter(zip(ids, ids[1:]))

    def merge_top_pair(self, ids, top_pair, new_id):
        '''
        Takes a list of token ids, a pair of ids and a new id.
        Returns a new list where every occurrence of the pair is replaced by new_id.
        '''

        merged = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and (ids[i], ids[i + 1]) == top_pair:
                merged.append(new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        return merged

    def fit(self, text, num_merges):
        '''
        Learns num_merges merges from the text.
        Each step merges the most frequent pair into a new id and records it in
        vocab and merges. Stops early if there are no pairs left.
        '''

        ids = list(text.encode('utf-8'))
        for _ in range(num_merges): 
            pairs = self.get_most_frequent_pairs(ids)
            if not pairs:
                break
            top_pair = max(pairs, key=pairs.get)
            new_id = len(self.vocab)
            ids = self.merge_top_pair(ids, top_pair, new_id)
            self.vocab[new_id] = self.vocab[top_pair[0]] + self.vocab[top_pair[1]]
            self.merges[top_pair] = new_id

    def encode(self, text):
        '''
        Turns text into a list of token ids.
        Starts from the utf-8 bytes and keeps applying the earliest learned merge
        that is present until none of the learned merges apply.
        '''

        ids = list(text.encode('utf-8'))
        while len(ids) >= 2:
            pairs = self.get_most_frequent_pairs(ids)
            pair = min(pairs, key=lambda p: self.merges.get(p, float('inf')))
            if pair not in self.merges:
                break
            ids = self.merge_top_pair(ids, pair, self.merges[pair])
        return ids

    def decode(self, token_ids):
        '''
        Turns a list of token ids back into text.
        Joins the bytes of all tokens first and decodes once, so characters that
        are split across tokens still come out right.
        '''

        data = b''.join(self.vocab[token_id] for token_id in token_ids)
        return data.decode('utf-8', errors='replace')


if __name__ == '__main__':
    training_text = urllib.request.urlopen(DATA_URL, timeout=30).read().decode('utf-8')
    tokenizer = BPETokenizer()
    tokenizer.fit(training_text, 50)
    sample = "Hello, world!"
    ids = tokenizer.encode(sample)
    print(len(tokenizer.vocab))   # should be 306 after 50 merges as 50 is set as an Hyperparameter 
    print(len(tokenizer.merges))  # should be 50
    
    print(ids)
    print(tokenizer.decode(ids))
    
    assert tokenizer.decode(tokenizer.encode(sample)) == sample
