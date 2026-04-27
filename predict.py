# predict.py — CLI inference tool
#
# Loads the saved model and predicts sentiment for any sentence you type.
#
# Usage:
#   python predict.py
#   python predict.py "This movie was absolutely fantastic"

import sys
import torch

import config
from dataset import load_vocab, encode
from model   import SentimentClassifier

LABELS = {0: "NEGATIVE 👎", 1: "POSITIVE 👍"}

device = (
    torch.device("mps")  if torch.backends.mps.is_available() else
    torch.device("cuda") if torch.cuda.is_available()         else
    torch.device("cpu")
)


def load_model():
    word2idx   = load_vocab(config.VOCAB_PATH)
    vocab_size = len(word2idx)

    model      = SentimentClassifier(vocab_size).to(device)
    checkpoint = torch.load(config.MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, word2idx


def predict(text: str, model, word2idx) -> dict:
    indices = encode(text, word2idx)
    if not indices:
        return {"label": "UNKNOWN", "confidence": 0.0, "probs": [0.5, 0.5]}

    flat    = torch.tensor(indices, dtype=torch.long).to(device)
    offsets = torch.tensor([0], dtype=torch.long).to(device)

    with torch.no_grad():
        probs = model.predict_proba(flat, offsets).squeeze()

    pred  = int(probs.argmax())
    return {
        "label":      LABELS[pred],
        "confidence": round(float(probs[pred]) * 100, 1),
        "negative":   round(float(probs[0]) * 100, 1),
        "positive":   round(float(probs[1]) * 100, 1),
    }


def main():
    print("🧠  Loading model …")
    model, word2idx = load_model()
    print("    Ready.\n")

    # Single sentence passed as argument
    if len(sys.argv) > 1:
        text   = " ".join(sys.argv[1:])
        result = predict(text, model, word2idx)
        print(f"  Text       : {text}")
        print(f"  Prediction : {result['label']}  ({result['confidence']}% confident)")
        print(f"  Negative   : {result['negative']}%")
        print(f"  Positive   : {result['positive']}%")
        return

    # Interactive loop
    print("  Type a sentence to classify.  'quit' to exit.\n")
    while True:
        try:
            text = input("  › ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("quit", "exit", "q", ""):
            break

        result = predict(text, model, word2idx)
        print(f"    → {result['label']}  ({result['confidence']}% confident)")
        print(f"       Negative {result['negative']}%  |  Positive {result['positive']}%\n")


if __name__ == "__main__":
    main()
