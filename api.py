from flask import Flask, request, jsonify
import joblib
import os
import math

app = Flask(__name__)

# ── Load model & vectorizer ────────────────────────────────────────────────────
BASE       = os.path.dirname(os.path.abspath(__file__))
SRC        = os.path.join(BASE, "src")
model      = joblib.load(os.path.join(SRC, "best_model.pkl"))
vectorizer = joblib.load(os.path.join(SRC, "tfidf_vectorizer.pkl"))
model_name = joblib.load(os.path.join(SRC, "best_model_name.pkl"))

def get_confidence(model, vec):
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vec)[0]
        return round(float(max(proba)) * 100, 2)
    elif hasattr(model, "decision_function"):
        score = model.decision_function(vec)[0]
        return round(1 / (1 + math.exp(-abs(score))) * 100, 2)
    return None

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "name":    "IBM AIML Spam Detector API",
        "model":   model_name,
        "version": "1.0.0",
        "endpoints": {
            "POST /predict":       "Classify a single message",
            "POST /predict/batch": "Classify multiple messages",
            "GET  /health":        "Health check"
        }
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": model_name})

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "message" not in data:
        return jsonify({"error": "Please provide a 'message' field in JSON body"}), 400

    message = data["message"].strip()
    if not message:
        return jsonify({"error": "Message cannot be empty"}), 400

    vec        = vectorizer.transform([message])
    pred       = model.predict(vec)[0]
    label      = "spam" if pred == 1 else "ham"
    confidence = get_confidence(model, vec)

    return jsonify({
        "message":    message,
        "prediction": label,
        "is_spam":    bool(pred == 1),
        "confidence": confidence,
        "model":      model_name
    })

@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    data = request.get_json()
    if not data or "messages" not in data:
        return jsonify({"error": "Please provide a 'messages' list in JSON body"}), 400

    messages = data["messages"]
    if not isinstance(messages, list) or len(messages) == 0:
        return jsonify({"error": "'messages' must be a non-empty list"}), 400
    if len(messages) > 100:
        return jsonify({"error": "Max 100 messages per batch"}), 400

    results = []
    for msg in messages:
        msg = str(msg).strip()
        vec  = vectorizer.transform([msg])
        pred = model.predict(vec)[0]
        results.append({
            "message":    msg,
            "prediction": "spam" if pred == 1 else "ham",
            "is_spam":    bool(pred == 1),
            "confidence": get_confidence(model, vec)
        })

    spam_count = sum(1 for r in results if r["is_spam"])
    return jsonify({
        "total":      len(results),
        "spam_count": spam_count,
        "ham_count":  len(results) - spam_count,
        "model":      model_name,
        "results":    results
    })

# ── Run ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"Starting IBM AIML Spam Detector API...")
    print(f"Model: {model_name}")
    print(f"Endpoints: http://localhost:5000")
    app.run(debug=True, port=5000)
