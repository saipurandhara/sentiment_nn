# model.py — Production PyTorch sentiment classifier
#
# Architecture:
#
#   word indices ──► EmbeddingBag ──► Dropout ──► Linear(hidden) ──► ReLU
#                                                                       │
#                                                         Dropout ──► Linear(classes)
#                                                                       │
#                                                                   raw scores (logits)
#
# CrossEntropyLoss handles softmax + cross-entropy together (numerically stable).

import torch
import torch.nn as nn
import config


class SentimentClassifier(nn.Module):
    """
    EmbeddingBag:
        Like a regular Embedding lookup, but automatically averages (mean pools)
        all the word vectors in each sentence into one single vector.
        This is exactly what we did by hand in the numpy version.

    Linear layers:
        Two fully-connected layers with a ReLU activation between them.
        This lets the model learn non-linear patterns (a single linear layer
        can only draw straight decision boundaries).

    Dropout:
        Randomly sets some activations to zero during training.
        This forces the network to not rely on any single neuron,
        which greatly reduces overfitting on the training data.
    """

    def __init__(self, vocab_size: int):
        super().__init__()

        # Embedding table: one row per word, each row is a vector of size EMBED_DIM
        # This table is LEARNED — it gets updated by backpropagation
        self.embedding = nn.EmbeddingBag(
            num_embeddings=vocab_size,
            embedding_dim=config.EMBED_DIM,
            mode="mean",          # average all word vectors in the sentence
            padding_idx=0         # ignore PAD tokens
        )

        self.classifier = nn.Sequential(
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.EMBED_DIM, config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.HIDDEN_DIM, config.NUM_CLASSES),
        )

        self._init_weights()

    def _init_weights(self):
        """
        Xavier initialisation — keeps the signal from growing or shrinking
        as it passes through many layers.  Better than random normal init.
        """
        nn.init.xavier_uniform_(self.embedding.weight)
        for layer in self.classifier:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, text: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """
        text    : flat 1-D tensor of word indices for the whole batch
        offsets : where each sentence starts inside 'text'
        returns : raw scores (logits) shape (batch_size, NUM_CLASSES)
                  NOT probabilities yet — CrossEntropyLoss applies softmax internally
        """
        embedded = self.embedding(text, offsets)    # (batch, EMBED_DIM)
        return self.classifier(embedded)             # (batch, NUM_CLASSES)

    def predict_proba(self, text: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """Return softmax probabilities — use this at inference time."""
        with torch.no_grad():
            logits = self.forward(text, offsets)
            return torch.softmax(logits, dim=-1)
