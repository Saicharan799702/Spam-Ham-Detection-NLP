import streamlit as st
import pickle

model = pickle.load(open("spam_model.pkl","rb"))
vectorizer = pickle.load(open("vectorizer.pkl","rb"))

st.title("SMS Spam Detection")

msg = st.text_area("Enter Message")

if st.button("Predict"):

    msg_vec = vectorizer.transform([msg])
    prediction = model.predict(msg_vec)

    if prediction[0] == 1:
        st.write("Spam Message")
    else:
        st.write("Not Spam")