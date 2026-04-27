# train.py — Production training loop
#
# Features:
#   ✅ Real IMDB dataset (50 000 reviews)
#   ✅ Adam optimiser with learning-rate scheduling
#   ✅ Train / val split with loss tracking each epoch
#   ✅ Early stopping (stops when val loss stops improving)
#   ✅ Saves the best checkpoint automatically
#   ✅ Prints a clean progress table

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import time
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

import config
from dataset import get_dataloaders
from model   import SentimentClassifier


# ─────────────────────────────────────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────────────────────
torch.manual_seed(config.SEED)

# Use GPU if available (MPS on Apple Silicon, CUDA on NVIDIA), else CPU
device = (
    torch.device("mps")  if torch.backends.mps.is_available() else
    torch.device("cuda") if torch.cuda.is_available()         else
    torch.device("cpu")
)
print(f"\n🖥️   Running on: {device}")


# ─────────────────────────────────────────────────────────────────────────────
# ONE EPOCH OF TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimiser, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for text, offsets, labels in loader:
        text, offsets, labels = text.to(device), offsets.to(device), labels.to(device)

        optimiser.zero_grad()            # clear gradients from the last step

        logits = model(text, offsets)    # forward pass → raw scores
        loss   = criterion(logits, labels)  # cross-entropy loss

        loss.backward()                  # backprop — compute all gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()                 # gradient descent step

        total_loss += loss.item() * labels.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += labels.size(0)

    return total_loss / total, correct / total


# ─────────────────────────────────────────────────────────────────────────────
# ONE EPOCH OF EVALUATION  (no gradient computation)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for text, offsets, labels in loader:
        text, offsets, labels = text.to(device), offsets.to(device), labels.to(device)

        logits = model(text, offsets)
        loss   = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += labels.size(0)

    return total_loss / total, correct / total


# ─────────────────────────────────────────────────────────────────────────────
# MAIN TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def main():
    train_loader, val_loader, test_loader, word2idx = get_dataloaders()
    vocab_size = len(word2idx)

    model     = SentimentClassifier(vocab_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimiser = Adam(model.parameters(), lr=config.LR, weight_decay=1e-5)

    # Reduce LR by half if val loss plateaus for 2 epochs
    scheduler = ReduceLROnPlateau(optimiser, mode="min", factor=0.5,
                                  patience=2)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n📐  Model parameters : {total_params:,}")
    print(f"📚  Vocab size       : {vocab_size:,}")
    print(f"🔢  Batch size       : {config.BATCH_SIZE}")
    print(f"🔁  Max epochs       : {config.EPOCHS}")

    print(f"\n{'Epoch':>6}  {'Train Loss':>10}  {'Train Acc':>10}  {'Val Loss':>10}  {'Val Acc':>10}  {'Time':>6}")
    print("─" * 64)

    best_val_loss  = float("inf")
    patience_count = 0
    os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)

    for epoch in range(1, config.EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, optimiser, criterion)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion)

        scheduler.step(val_loss)
        elapsed = time.time() - t0

        improved = "⬇️" if val_loss < best_val_loss else ""
        print(f"{epoch:>6}  {train_loss:>10.4f}  {train_acc*100:>9.2f}%"
              f"  {val_loss:>10.4f}  {val_acc*100:>9.2f}%  {elapsed:>5.1f}s  {improved}")

        # Save the best model checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_count = 0
            torch.save({
                "epoch":      epoch,
                "model_state": model.state_dict(),
                "val_loss":   val_loss,
                "val_acc":    val_acc,
                "vocab_size": vocab_size,
            }, config.MODEL_PATH)
        else:
            patience_count += 1
            if patience_count >= config.PATIENCE:
                print(f"\n⏹️   Early stopping at epoch {epoch} (no improvement for {config.PATIENCE} epochs)")
                break

    # ── Final test evaluation ─────────────────────────────────────────────────
    print(f"\n✅  Best model saved to: {config.MODEL_PATH}")
    print(f"    Best val loss: {best_val_loss:.4f}")

    # Load best checkpoint and run on held-out test set
    checkpoint = torch.load(config.MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test_loss, test_acc = evaluate(model, test_loader, criterion)

    print(f"\n🧪  Test set results:")
    print(f"    Loss     : {test_loss:.4f}")
    print(f"    Accuracy : {test_acc*100:.2f}%")
    print(f"\n   Industry benchmark for this architecture: ~88-90% on IMDB")


if __name__ == "__main__":
    main()
