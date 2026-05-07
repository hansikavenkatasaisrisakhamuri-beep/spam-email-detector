import streamlit as st
import pickle

st.title("📩 Spam Message Detector")

# Load saved model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

user_input = st.text_input("Enter a message:")

if st.button("Check"):
    spam_keywords = ["win", "money", "free", "prize", "offer", "click", "cash"]

    if any(word in user_input.lower() for word in spam_keywords):
        st.error("🚫 Spam message")
    else:
        msg = vectorizer.transform([user_input])
        result = model.predict(msg)

        if result[0] == 1:
            st.error("🚫 Spam message")
        else:
            st.success("✅ Not Spam")