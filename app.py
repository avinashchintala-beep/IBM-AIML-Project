import streamlit as st
import joblib
import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(BASE, "src")
RES  = os.path.join(BASE, "results")

# ── Load model & vectorizer ────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model_path = os.path.join(SRC, "best_model.pkl")
    vec_path   = os.path.join(SRC, "tfidf_vectorizer.pkl")
    # Fall back to original model if best_model not yet trained
    if not os.path.exists(model_path):
        model_path = os.path.join(SRC, "spam_model.pkl")
    model      = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)

    metrics = None
    metrics_path = os.path.join(SRC, "metrics.pkl")
    if os.path.exists(metrics_path):
        metrics = joblib.load(metrics_path)

    name_path = os.path.join(SRC, "best_model_name.pkl")
    model_name = joblib.load(name_path) if os.path.exists(name_path) else "Naive Bayes"

    return model, vectorizer, metrics, model_name

model, vectorizer, metrics, model_name = load_artifacts()

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="📧 Spam / Phishing Detector",
    page_icon="📧",
    layout="wide"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .spam-box  { background:#ffe0e0; border-left:6px solid #e53935;
                 padding:16px 20px; border-radius:8px; font-size:1.4rem; font-weight:700; }
    .ham-box   { background:#e0f7e9; border-left:6px solid #43a047;
                 padding:16px 20px; border-radius:8px; font-size:1.4rem; font-weight:700; }
    .metric-card { background:#f0f4ff; border-radius:10px; padding:14px 18px;
                   text-align:center; box-shadow:0 2px 6px rgba(0,0,0,.08); }
    .metric-card h2 { margin:0; font-size:2rem; }
    .metric-card p  { margin:0; color:#555; font-size:.85rem; }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("📧 SMS Spam / Phishing Detector")
st.caption(f"Powered by **{model_name}** · IBM AIML Project")
st.markdown("---")

# ── Two-column layout ──────────────────────────────────────────────────────────
col_left, col_right = st.columns([3, 2], gap="large")

with col_left:
    st.subheader("🔍 Classify a Message")
    user_input = st.text_area(
        "Paste or type your SMS / email message below:",
        height=180,
        placeholder="e.g.  Congratulations! You've won a FREE iPhone. Click here to claim now..."
    )

    predict_btn = st.button("🚀 Predict", use_container_width=True, type="primary")

    if predict_btn:
        if not user_input.strip():
            st.warning("⚠️ Please enter a message first.")
        else:
            vec = vectorizer.transform([user_input])
            pred = model.predict(vec)[0]

            # Confidence (probability) — not all models support predict_proba
            confidence = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(vec)[0]
                confidence = proba[pred] * 100
            elif hasattr(model, "decision_function"):
                score = model.decision_function(vec)[0]
                import math
                confidence = round(1 / (1 + math.exp(-abs(score))) * 100, 1)

            st.markdown("<br>", unsafe_allow_html=True)
            if pred == 1:
                conf_str = f" &nbsp;|&nbsp; Confidence: {confidence:.1f}%" if confidence else ""
                st.markdown(
                    f'<div class="spam-box">🚨 SPAM / PHISHING{conf_str}</div>',
                    unsafe_allow_html=True
                )
                st.error("⚠️ This message looks suspicious. Do NOT click any links or share personal info.")
            else:
                conf_str = f" &nbsp;|&nbsp; Confidence: {confidence:.1f}%" if confidence else ""
                st.markdown(
                    f'<div class="ham-box">✅ HAM (Legitimate){conf_str}</div>',
                    unsafe_allow_html=True
                )
                st.success("👍 This message appears to be legitimate.")

    # ── Quick test samples ─────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("⚡ Quick Test Samples")
    col_s1, col_s2 = st.columns(2)
    spam_samples = [
        "WINNER! You have been selected for a £1000 prize. Call 08712300220 NOW!",
        "Free entry in 2 a wkly comp to win FA Cup final tkts. Text FA to 87121",
        "Urgent! Your account has been compromised. Click here to verify immediately.",
    ]
    ham_samples = [
        "Hey, are we still meeting for lunch tomorrow?",
        "Your package has been dispatched and will arrive by Thursday.",
        "Can you please call me when you get a chance? Thanks!",
    ]
    with col_s1:
        st.markdown("**🔴 Spam examples**")
        for s in spam_samples:
            if st.button(s[:55] + "…", key=s):
                st.session_state["sample"] = s
                st.rerun()
    with col_s2:
        st.markdown("**🟢 Ham examples**")
        for h in ham_samples:
            if st.button(h[:55] + "…", key=h):
                st.session_state["sample"] = h
                st.rerun()

    # Autofill from sample click
    if "sample" in st.session_state:
        st.info(f"📋 Sample loaded — click **Predict** above.\n\n> {st.session_state['sample']}")

with col_right:
    st.subheader("📊 Model Performance")

    if metrics:
        for m_name, m_vals in metrics.items():
            tag = " ⭐" if m_name == model_name else ""
            with st.expander(f"{m_name}{tag}", expanded=(m_name == model_name)):
                c1, c2, c3, c4 = st.columns(4)
                for col, (k, v) in zip([c1,c2,c3,c4], m_vals.items()):
                    col.markdown(
                        f'<div class="metric-card"><h2>{v:.2%}</h2><p>{k}</p></div>',
                        unsafe_allow_html=True
                    )
    else:
        st.info("Run `python src/train_models.py` to see full model comparison.")

    # ── Result images ──────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📈 Visualizations")

    image_map = {
        "Model Comparison":       "model_comparison.png",
        "Confusion Matrix":       "confusion_matrix.png",
        "Spam vs Ham":            "spam_vs_ham.png",
        "Avg Message Length":     "average_message_length.png",
    }
    tabs = st.tabs(list(image_map.keys()))
    for tab, (title, fname) in zip(tabs, image_map.items()):
        with tab:
            img_path = os.path.join(RES, fname)
            if os.path.exists(img_path):
                st.image(img_path, use_container_width=True)
            else:
                st.caption(f"_{fname} not found. Run training script first._")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("IBM AIML Project · Spam & Phishing SMS Filter · Built with Streamlit 🎈")
