# evaluate.py — Full metrics report on the test set
#
# Run AFTER training:  python evaluate.py
#
# Prints:
#   - Accuracy, Precision, Recall, F1 (the four standard NLP metrics)
#   - Confusion matrix
#   - 5 most confident correct predictions
#   - 5 hardest failures (high-confidence wrong predictions)

import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

import config
from dataset import get_dataloaders, load_vocab
from model   import SentimentClassifier

LABELS = ["negative", "positive"]

device = (
    torch.device("mps")  if torch.backends.mps.is_available() else
    torch.device("cuda") if torch.cuda.is_available()         else
    torch.device("cpu")
)


@torch.no_grad()
def collect_predictions(model, loader):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    for text, offsets, labels in loader:
        text, offsets = text.to(device), offsets.to(device)
        probs  = model.predict_proba(text, offsets)
        preds  = probs.argmax(1)

        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.tolist())
        all_probs.extend(probs.cpu().tolist())

    return all_preds, all_labels, all_probs


def main():
    print("📊  Loading model and test data …")
    _, _, test_loader, word2idx = get_dataloaders()
    vocab_size = len(word2idx)

    model = SentimentClassifier(vocab_size).to(device)
    checkpoint = torch.load(config.MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    print(f"    Loaded checkpoint from epoch {checkpoint['epoch']}")

    preds, labels, probs = collect_predictions(model, test_loader)

    # ── Core metrics ─────────────────────────────────────────────────────────
    print("\n" + "═" * 50)
    print("  CLASSIFICATION REPORT")
    print("═" * 50)
    print(classification_report(labels, preds, target_names=LABELS))

    # ── Confusion matrix ─────────────────────────────────────────────────────
    cm = confusion_matrix(labels, preds)
    print("  CONFUSION MATRIX")
    print(f"  {'':12}  Pred NEG  Pred POS")
    print(f"  {'True NEG':12}  {cm[0,0]:8d}  {cm[0,1]:8d}")
    print(f"  {'True POS':12}  {cm[1,0]:8d}  {cm[1,1]:8d}")

    tn, fp, fn, tp = cm.ravel()
    print(f"\n  True Positives  (correctly called positive) : {tp:,}")
    print(f"  True Negatives  (correctly called negative) : {tn:,}")
    print(f"  False Positives (negative called positive)  : {fp:,}")
    print(f"  False Negatives (positive called negative)  : {fn:,}")


if __name__ == "__main__":
    main()
