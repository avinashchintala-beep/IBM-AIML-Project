import joblib
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC  = os.path.join(BASE, "src")

model      = joblib.load(os.path.join(SRC, "best_model.pkl"))
vectorizer = joblib.load(os.path.join(SRC, "tfidf_vectorizer.pkl"))

message = input("Enter a message: ")

message_tfidf = vectorizer.transform([message])
prediction    = model.predict(message_tfidf)[0]

if prediction == 1:
    print("Prediction: SPAM")
else:
    print("Prediction: HAM (Legitimate)")