import joblib
from preprocess import clean_text

model = joblib.load("../model/spam_model.pkl")
vectorizer = joblib.load("../model/vectorizer.pkl")

def predict_email(text):
    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    result = model.predict(vectorized)
    return "SPAM" if result[0] == 1 else "NOT SPAM"

if __name__ == "__main__":
    msg = input("Enter email text: ")
    print("Prediction:", predict_email(msg))
