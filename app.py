import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences


with open("model.pk1", "rb") as f:  
    model = pickle.load(f)

with open("tokenizer (1).pkl", "rb") as f:  
    tokenizer = pickle.load(f)

MAX_LEN = 200  
THRESH = 0.5  


st.markdown(
    """
    <style>
        body, .stApp {background: linear-gradient(to right,#8360c3,#2ebf91);}
        .block-container {padding-top: 5vh;}
        .title {color: white; text-align: center; font-size: 2.2rem;
                text-shadow: 1px 1px 3px rgba(0,0,0,.4);}
        .box   {background: rgba(255,255,255,.15); border-radius: 1rem;
                padding: 40px; margin: 0 auto; width: 500px;
                box-shadow: 0 8px 32px rgba(31,38,135,.37);
                backdrop-filter: blur(10px);}
        input, textarea  {border-radius: .5rem !important;}
        button  {background:#ff4081; border:none; border-radius:.5rem;
                 font-weight:600;} button:hover{background:#ff1c68;}
    </style>
    """,
    unsafe_allow_html=True,
)

# UI 
st.markdown(
    '<div class="title">Sentiment&nbsp;Analysis&nbsp;App</div>', unsafe_allow_html=True
)
with st.container():
    st.markdown('<div class="box">', unsafe_allow_html=True)
    review_text = st.text_input("Enter a movie review:")

    if st.button("Predict"):
        if not review_text.strip():
            st.warning("⚠️  Please type a review first!")
        else:
            
            seq = tokenizer.texts_to_sequences([review_text])
            padded = pad_sequences(
                seq, maxlen=MAX_LEN, padding="post", truncating="post"
            )
            
            prob = float(model.predict(padded)[0])  
            label = "Positive 😊" if prob >= THRESH else "Negative 😞"
            color_fn = st.success if prob >= THRESH else st.error
            color_fn(f"**{label}**  \nConfidence ≈ {prob:.2f}")

    st.markdown("</div>", unsafe_allow_html=True)
