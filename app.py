import streamlit as st
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("📩 Spam Email Detection Dashboard")

message = st.text_area("Enter your message:")

if st.button("Predict"):
    transformed_message = vectorizer.transform([message])
    prediction = model.predict(transformed_message)

    if prediction[0] == 1:
        st.error("🚨 This is a SPAM message!")
    else:
        st.success("✅ This is NOT Spam (Ham)")