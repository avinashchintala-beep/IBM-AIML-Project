import joblib

model = joblib.load("src/spam_model.pkl")
vectorizer = joblib.load("src/tfidf_vectorizer.pkl")

message = input("Enter a message: ")

message_tfidf = vectorizer.transform([message])
prediction = model.predict(message_tfidf)[0]

if prediction == 1:
    print("Prediction: SPAM")
else:
    print("Prediction: HAM")