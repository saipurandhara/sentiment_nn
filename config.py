# config.py — all hyperparameters in one place
# Change these to experiment without touching any other file.

EMBED_DIM    = 64       # size of each word's embedding vector
HIDDEN_DIM   = 128      # neurons in the hidden layer
NUM_CLASSES  = 2        # positive / negative
MIN_FREQ     = 3        # ignore words that appear fewer than this many times
MAX_VOCAB    = 20_000   # cap vocabulary size to keep the model lean
BATCH_SIZE   = 64
EPOCHS       = 10
LR           = 3e-3     # learning rate for Adam optimiser
DROPOUT      = 0.3      # randomly zero out 30% of activations to prevent overfitting
PATIENCE     = 3        # stop early if val loss doesn't improve for this many epochs
SEED         = 42

# Where to save the trained model and vocabulary
MODEL_PATH   = "saved_model/sentiment_model.pt"
VOCAB_PATH   = "saved_model/vocab.json"
