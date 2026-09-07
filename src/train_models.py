import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix,
                             classification_report)

# ─── 1. Load dataset ───────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data = pd.read_csv(
    os.path.join(BASE, "dataset", "SMSSpamCollection"),
    sep="\t", header=None, names=["label", "message"]
)
data["label_num"] = (data["label"] == "spam").astype(int)

print(f"Dataset loaded: {len(data)} rows")
print(data["label"].value_counts())

# ─── 2. EDA plots ──────────────────────────────────────────────────────────────
os.makedirs(os.path.join(BASE, "results"), exist_ok=True)

# Spam vs Ham
plt.figure(figsize=(5, 4))
data["label"].value_counts().plot(kind="bar", color=["steelblue", "tomato"], edgecolor="black")
plt.title("Spam vs Ham Distribution")
plt.xlabel("Label"); plt.ylabel("Count")
plt.xticks(rotation=0); plt.tight_layout()
plt.savefig(os.path.join(BASE, "results", "spam_vs_ham.png"), dpi=120)
plt.close()

# Average message length
data["msg_length"] = data["message"].apply(len)
plt.figure(figsize=(6, 4))
data.groupby("label")["msg_length"].mean().plot(kind="bar", color=["steelblue", "tomato"], edgecolor="black")
plt.title("Average Message Length")
plt.xlabel("Label"); plt.ylabel("Characters")
plt.xticks(rotation=0); plt.tight_layout()
plt.savefig(os.path.join(BASE, "results", "average_message_length.png"), dpi=120)
plt.close()

# ─── 3. Vectorize ──────────────────────────────────────────────────────────────
X = data["message"]
y = data["label_num"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_tf = vectorizer.fit_transform(X_train)
X_test_tf  = vectorizer.transform(X_test)

# ─── 4. Train all models ───────────────────────────────────────────────────────
models = {
    "Naive Bayes":        MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM (Linear)":       LinearSVC(max_iter=1000),
}

results = {}
best_f1 = 0
best_name = ""
best_model = None

for name, clf in models.items():
    clf.fit(X_train_tf, y_train)
    preds = clf.predict(X_test_tf)
    acc  = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec  = recall_score(y_test, preds)
    f1   = f1_score(y_test, preds)
    results[name] = {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1}
    print(f"\n{name}:\n{classification_report(y_test, preds, target_names=['ham','spam'])}")
    if f1 > best_f1:
        best_f1 = f1
        best_name = name
        best_model = clf

print(f"\n[BEST] Model: {best_name}  (F1={best_f1:.4f})")

# ─── 5. Confusion matrix for best model ────────────────────────────────────────
preds_best = best_model.predict(X_test_tf)
cm = confusion_matrix(y_test, preds_best)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
plt.title(f"Confusion Matrix — {best_name}")
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout()
plt.savefig(os.path.join(BASE, "results", "confusion_matrix.png"), dpi=120)
plt.close()

# ─── 6. Model comparison bar chart ────────────────────────────────────────────
metrics_df = pd.DataFrame(results).T
metrics_df.plot(kind="bar", figsize=(8, 5), colormap="Set2", edgecolor="black")
plt.title("Model Comparison")
plt.xlabel("Model"); plt.ylabel("Score")
plt.ylim(0.8, 1.02); plt.xticks(rotation=15)
plt.legend(loc="lower right"); plt.tight_layout()
plt.savefig(os.path.join(BASE, "results", "model_comparison.png"), dpi=120)
plt.close()

# ─── 7. Save artefacts ────────────────────────────────────────────────────────
joblib.dump(best_model,  os.path.join(BASE, "src", "best_model.pkl"))
joblib.dump(vectorizer,  os.path.join(BASE, "src", "tfidf_vectorizer.pkl"))
joblib.dump(results,     os.path.join(BASE, "src", "metrics.pkl"))
joblib.dump(best_name,   os.path.join(BASE, "src", "best_model_name.pkl"))
print("\n[DONE] All artefacts saved.")
