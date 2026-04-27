# dataset.py
# Downloads the real IMDB dataset (50 000 movie reviews) from HuggingFace,
# builds a vocabulary, and returns DataLoader objects ready for training.

import re
import json
import os
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from datasets import load_dataset          # pip install datasets

import config


# ─────────────────────────────────────────────────────────────────────────────
# 1. TEXT PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def clean(text: str) -> list[str]:
    """
    Lowercase, strip HTML tags, keep only letters, split into tokens.
    Returns a list of words, e.g. ["great", "film", "loved", "it"]
    """
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)          # remove HTML (<br /> etc.)
    text = re.sub(r"[^a-z\s]", " ", text)          # keep only letters
    return text.split()


# ─────────────────────────────────────────────────────────────────────────────
# 2. VOCABULARY
# ─────────────────────────────────────────────────────────────────────────────

PAD = "<PAD>"    # padding token — used to make all sequences the same length
UNK = "<UNK>"   # unknown token — used for words not seen during training


def build_vocab(texts: list[str]) -> dict[str, int]:
    """
    Count every word across all texts.
    Keep only words that appear at least MIN_FREQ times.
    Cap at MAX_VOCAB size.
    Always reserve index 0 for <PAD> and 1 for <UNK>.
    """
    counter = Counter()
    for text in texts:
        counter.update(clean(text))

    # Sort by frequency descending, keep the top MAX_VOCAB - 2
    most_common = [w for w, c in counter.most_common(config.MAX_VOCAB - 2)
                   if c >= config.MIN_FREQ]

    word2idx = {PAD: 0, UNK: 1}
    for word in most_common:
        word2idx[word] = len(word2idx)

    return word2idx


def save_vocab(word2idx: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(word2idx, f)


def load_vocab(path: str) -> dict[str, int]:
    with open(path) as f:
        return json.load(f)


def encode(text: str, word2idx: dict) -> list[int]:
    """Convert a raw text string into a list of integer indices."""
    return [word2idx.get(w, 1) for w in clean(text)]   # 1 = UNK


# ─────────────────────────────────────────────────────────────────────────────
# 3. PYTORCH DATASET
# ─────────────────────────────────────────────────────────────────────────────

class IMDBDataset(Dataset):
    """
    Wraps the raw IMDB data so PyTorch's DataLoader can batch it.
    Each item is (list_of_word_indices, label).
    """

    def __init__(self, texts: list[str], labels: list[int], word2idx: dict):
        self.encoded = [encode(t, word2idx) for t in texts]
        self.labels  = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.encoded[idx], self.labels[idx]


def collate_fn(batch):
    """
    DataLoader calls this to combine individual samples into a batch.

    Problem: sentences have different lengths.
    Solution: pad all sequences in this batch to the length of the longest one.
    PyTorch's EmbeddingBag handles variable-length input, so we also build
    an 'offsets' tensor that marks where each sequence starts in the flat list.
    """
    texts, labels = zip(*batch)

    # Flatten all word-index lists into one long 1-D tensor
    flat   = torch.tensor([idx for seq in texts for idx in seq], dtype=torch.long)

    # offsets[i] = position in 'flat' where sentence i begins
    offsets = torch.tensor(
        [0] + [len(seq) for seq in texts[:-1]],
        dtype=torch.long
    ).cumsum(0)

    labels = torch.tensor(labels, dtype=torch.long)
    return flat, offsets, labels


# ─────────────────────────────────────────────────────────────────────────────
# 4. LOAD EVERYTHING — called by train.py
# ─────────────────────────────────────────────────────────────────────────────

def get_dataloaders():
    """
    1. Download IMDB from HuggingFace (cached after first run)
    2. Build vocabulary from training texts
    3. Split training data into train 90% / val 10%
    4. Return (train_loader, val_loader, test_loader, word2idx)
    """
    print("📥  Loading IMDB dataset …")
    raw = load_dataset("imdb")            # 25 000 train + 25 000 test reviews

    train_texts  = raw["train"]["text"]
    train_labels = raw["train"]["label"]
    test_texts   = raw["test"]["text"]
    test_labels  = raw["test"]["label"]

    print(f"    Train: {len(train_texts):,}  |  Test: {len(test_texts):,}")

    print("🔤  Building vocabulary …")
    word2idx = build_vocab(train_texts)
    print(f"    Vocabulary size: {len(word2idx):,} words")
    save_vocab(word2idx, config.VOCAB_PATH)

    # Build datasets
    full_train = IMDBDataset(train_texts, train_labels, word2idx)
    test_ds    = IMDBDataset(test_texts,  test_labels,  word2idx)

    # 90/10 train/val split
    val_size   = int(0.1 * len(full_train))
    train_size = len(full_train) - val_size
    train_ds, val_ds = random_split(
        full_train, [train_size, val_size],
        generator=torch.Generator().manual_seed(config.SEED)
    )

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE,
                              shuffle=True,  collate_fn=collate_fn)
    val_loader   = DataLoader(val_ds,   batch_size=config.BATCH_SIZE,
                              shuffle=False, collate_fn=collate_fn)
    test_loader  = DataLoader(test_ds,  batch_size=config.BATCH_SIZE,
                              shuffle=False, collate_fn=collate_fn)

    return train_loader, val_loader, test_loader, word2idx
