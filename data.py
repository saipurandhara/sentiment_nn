"""
data.py — Tiny labelled dataset + vocabulary builder
"""

# ── Raw dataset ───────────────────────────────────────────────────────────────
# Each entry is (sentence, label).  Labels: 0 = negative, 1 = positive
RAW = [
    ("i love this movie",              1),
    ("great film amazing acting",      1),
    ("wonderful and brilliant story",  1),
    ("really enjoyed it very fun",     1),
    ("excellent outstanding work",     1),
    ("best film i have ever seen",     1),
    ("so good highly recommend it",    1),

    ("terrible movie awful acting",    0),
    ("boring and completely bad",      0),
    ("horrible waste of my time",      0),
    ("disappointing and very dull",    0),
    ("worst film ever made",           0),
    ("hated it so bad and slow",       0),
    ("not good at all very poor",      0),
]

LABEL_NAMES = {0: "negative", 1: "positive"}


def build_vocab(sentences):
    """
    Assign a unique integer index to every word seen in the training data.
    Returns:  word -> index  dict,  plus a special <UNK> token for unseen words.
    """
    word2idx = {"<UNK>": 0}
    for sentence in sentences:
        for word in sentence.split():
            if word not in word2idx:
                word2idx[word] = len(word2idx)
    return word2idx


def encode(sentence, word2idx):
    """Convert a sentence string into a list of word indices."""
    return [word2idx.get(word, 0) for word in sentence.split()]


def load_data():
    sentences = [s for s, _ in RAW]
    labels    = [y for _, y in RAW]
    word2idx  = build_vocab(sentences)
    encoded   = [encode(s, word2idx) for s in sentences]
    return encoded, labels, word2idx
