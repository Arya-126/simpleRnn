import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Embedding, LSTM, SimpleRNN
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.datasets import imdb

word_index = imdb.get_word_index()

revese_word_index = dict((value, key) for (key, value) in word_index.items())

model=load_model('simple_rnn_imdb.h5')  

def decode_review(text):
    return ' '.join([revese_word_index.get(i - 3, '?') for i in text])

def preprocess_text(text):
    tokens = text.lower().split()
    token_ids = [word_index.get(word, 2) + 3 for word in tokens]
    return sequence.pad_sequences([token_ids], maxlen=500)

def predict_sentiment(text):
    processed_text = preprocess_text(text)
    prediction = model.predict(processed_text)
    return "Positive" if prediction[0][0] > 0.5 else "Negative"

import streamlit as st 
st.title("IMDB Movie Review Sentiment Analysis")
st.write("Enter a movie review below to predict its sentiment (Positive/Negative).")

user_input = st.text_area("Movie Review")
if st.button("Predict Sentiment"):
    if user_input:
        result = predict_sentiment(user_input)
        if result == "Positive":
            st.write(f'Predicted Sentiment: **:green[**{result}**]**')
        else:
            st.write(f'Predicted Sentiment: **{result}**')
else:
    st.write("Please enter a movie review to analyze.")