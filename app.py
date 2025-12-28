import streamlit as st
import joblib
from src.preprocess import clean_text

# Load model and vectorizer
model = joblib.load("model/spam_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

st.set_page_config(page_title="Email Spam Detection", page_icon="📧")

st.title("📧 Email Spam Detection System")
st.write("Check whether an email message is **Spam** or **Not Spam** using Machine Learning.")

user_input = st.text_area("✉️ Enter Email Message")

if st.button("Check Email"):
    if user_input.strip() == "":
        st.warning("Please enter an email message.")
    else:
        cleaned_text = clean_text(user_input)
        vectorized_text = vectorizer.transform([cleaned_text])
        prediction = model.predict(vectorized_text)

        if prediction[0] == 1:
            st.error("🚫 This email is **SPAM**")
        else:
            st.success("✅ This email is **NOT SPAM**")
