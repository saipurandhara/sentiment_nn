# app.py — Production Flask REST API
#
# Run:   python app.py
# Then hit it with curl or any HTTP client:
#
#   curl -X POST http://localhost:5001/predict \
#        -H "Content-Type: application/json" \
#        -d '{"text": "This movie was absolutely fantastic!"}'
#
# Response:
#   {
#     "label":      "positive",
#     "confidence": 96.3,
#     "probabilities": { "negative": 3.7, "positive": 96.3 }
#   }

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
import time
import torch
from flask import Flask, request, jsonify

import config
from dataset import load_vocab, encode
from model   import SentimentClassifier

app = Flask(__name__)

# ── Load model once at startup (not per request) ──────────────────────────────
device = (
    torch.device("mps")  if torch.backends.mps.is_available() else
    torch.device("cuda") if torch.cuda.is_available()         else
    torch.device("cpu")
)

print(f"🖥️  Device: {device}")
print("🧠  Loading model …")

word2idx   = load_vocab(config.VOCAB_PATH)
vocab_size = len(word2idx)
model      = SentimentClassifier(vocab_size).to(device)
checkpoint = torch.load(config.MODEL_PATH, map_location=device)
model.load_state_dict(checkpoint["model_state"])
model.eval()

print(f"✅  Model ready — vocab: {vocab_size:,} words  |  trained epoch: {checkpoint['epoch']}\n")


# ── Helper ────────────────────────────────────────────────────────────────────

def run_inference(text: str) -> dict:
    indices = encode(text, word2idx)
    if not indices:
        return {"label": "unknown", "confidence": 0.0,
                "probabilities": {"negative": 50.0, "positive": 50.0}}

    flat    = torch.tensor(indices, dtype=torch.long).to(device)
    offsets = torch.tensor([0], dtype=torch.long).to(device)

    with torch.no_grad():
        probs = model.predict_proba(flat, offsets).squeeze()

    pred  = int(probs.argmax())
    label = "positive" if pred == 1 else "negative"
    return {
        "label":      label,
        "confidence": round(float(probs[pred]) * 100, 2),
        "probabilities": {
            "negative": round(float(probs[0]) * 100, 2),
            "positive": round(float(probs[1]) * 100, 2),
        }
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Body: { "text": "your sentence here" }
    """
    data = request.get_json(silent=True)
    if not data or "text" not in data:
        return jsonify({"error": "Send JSON with a 'text' field."}), 400

    text = str(data["text"]).strip()
    if not text:
        return jsonify({"error": "'text' cannot be empty."}), 400

    t0     = time.perf_counter()
    result = run_inference(text)
    result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    result["input_text"] = text

    return jsonify(result)


@app.route("/health", methods=["GET"])
def health():
    """GET /health — for load balancers / uptime monitors"""
    return jsonify({"status": "ok", "vocab_size": vocab_size,
                    "model_epoch": checkpoint["epoch"]})


@app.route("/batch", methods=["POST"])
def batch_predict():
    """
    POST /batch
    Body: { "texts": ["sentence 1", "sentence 2", ...] }
    Classifies up to 32 texts in one call.
    """
    data = request.get_json(silent=True)
    if not data or "texts" not in data or not isinstance(data["texts"], list):
        return jsonify({"error": "Send JSON with a 'texts' array."}), 400

    texts = data["texts"][:32]   # safety cap
    t0    = time.perf_counter()

    results = []
    for text in texts:
        r = run_inference(str(text).strip())
        r["input_text"] = text
        results.append(r)

    return jsonify({
        "results":    results,
        "count":      len(results),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    })


# ── Start server ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🚀  Starting API server on http://localhost:5001\n")
    print("  Endpoints:")
    print("    POST /predict  — classify one text")
    print("    POST /batch    — classify up to 32 texts")
    print("    GET  /health   — check if server is up\n")
    app.run(host="0.0.0.0", port=5001, debug=False)
