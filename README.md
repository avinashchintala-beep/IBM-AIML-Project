# 📧 IBM AIML Project — SMS Spam & Phishing Detector

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.63-red?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-latest-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)

A machine learning web application that classifies SMS messages as **Spam / Phishing** or **Legitimate (Ham)** using three ML models, with a live Streamlit UI.

---

## 🚀 Live Demo

Run locally:
```bash
streamlit run app.py
```
Then open → **http://localhost:8501**

---

## 📁 Project Structure

```
IBM-AIML-Project/
├── app.py                          # Streamlit web app
├── dataset/
│   └── SMSSpamCollection           # 5,572 labelled SMS messages
├── notebooks/
│   └── spam_phishing_filter.ipynb  # Full EDA + training notebook
├── results/
│   ├── spam_vs_ham.png
│   ├── average_message_length.png
│   ├── confusion_matrix.png
│   └── model_comparison.png
└── src/
    ├── train_models.py             # Training script (all 3 models)
    ├── predict.py                  # CLI predictor
    ├── best_model.pkl              # Best trained model (SVM)
    ├── tfidf_vectorizer.pkl        # Fitted TF-IDF vectorizer
    ├── metrics.pkl                 # Model performance metrics
    └── best_model_name.pkl         # Name of best model
```

---

## 🧠 Models Trained & Compared

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Naive Bayes | 97% | 100% | 79% | 0.88 |
| Logistic Regression | 97% | 100% | 78% | 0.88 |
| **SVM (Linear) ⭐** | **98%** | **98%** | **88%** | **0.93** |

**Best Model: SVM (Linear)** — highest F1 score on spam class.

---

## 📊 Dataset

- **Source:** [UCI SMS Spam Collection](https://archive.ics.uci.edu/ml/datasets/sms+spam+collection)
- **Size:** 5,572 messages
- **Labels:** `ham` (4,825) · `spam` (747)
- **Format:** Tab-separated `.txt` file

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/avinashchintala-beep/IBM-AIML-Project.git
cd IBM-AIML-Project
```

### 2. Install dependencies
```bash
pip install scikit-learn pandas numpy matplotlib seaborn joblib streamlit
```

### 3. Train models (optional — pre-trained models included)
```bash
python src/train_models.py
```

### 4. Launch the web app
```bash
streamlit run app.py
```

### 5. Or use the CLI predictor
```bash
python src/predict.py
```

---

## 🌐 Web App Features

- 📝 **Text input** — paste any SMS or email message
- 🚀 **Predict** — instantly classifies as SPAM or HAM with confidence %
- ⚡ **Quick test samples** — 3 spam + 3 ham examples built-in
- 📊 **Model metrics panel** — accuracy, precision, recall, F1 for all models
- 📈 **Visualization tabs** — model comparison, confusion matrix, data distribution charts

---

## 🖼️ Screenshots

| Spam Detected | Ham Detected |
|---|---|
| 🚨 Red alert with confidence % | ✅ Green confirmation with confidence % |

---

## 🔧 How It Works

1. **Preprocessing** — raw SMS text is cleaned
2. **Vectorization** — TF-IDF converts text to numeric features (5,000 features)
3. **Classification** — SVM (Linear) predicts spam (1) or ham (0)
4. **Confidence** — decision function score converted to probability

---

## 📄 License

MIT License © 2026 — IBM AIML Project
