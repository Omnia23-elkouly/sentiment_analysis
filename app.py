import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ===============================
# 📂 تحميل الملفات المحفوظة
# ===============================
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

with open("idf.pkl", "rb") as f:
    idf = pickle.load(f)   # ده NumPy array

# ===============================
# 🔮 دالة التنبؤ
# ===============================
def predict_sentiment(text):
    # Bag of Words
    vec = vectorizer.transform([text]).toarray().astype(float)

    # TF
    total_words = vec.sum()
    if total_words == 0:
        total_words = 1e-6
    tf_vec = vec / total_words

    # TF-IDF
    tfidf_vec = tf_vec * idf.values.reshape(1, -1)

    # Prediction
    return model.predict(tfidf_vec)[0]

# ===============================
# 🎨 واجهة Streamlit
# ===============================
st.set_page_config(page_title="Sentiment Analysis", page_icon="💬", layout="centered")

st.title("💬 Sentiment Analysis App")
st.write("اكتب أي جملة وشوف التصنيف بتاعها (Positive / Negative / Neutral)")

# مربع إدخال النص
user_input = st.text_area("✍️ اكتب جملة هنا:")

# زرار التوقع
if st.button("تحليل"):
    if user_input.strip():
        result = predict_sentiment(user_input.strip())
        st.success(f"🎯 التصنيف المتوقع: **{result.upper()}**")
    else:
        st.warning("⚠️ من فضلك اكتب جملة قبل التحليل")

# مثال لجمل جاهزة
st.sidebar.header("🔍 جمل تجريبية")
examples = [
    "The company reported huge losses in the last quarter",
    "Profits are expected to increase significantly",
    "The project is ongoing without major changes"
]

for ex in examples:
    if st.sidebar.button(ex):
        result = predict_sentiment(ex)
        st.sidebar.info(f"{ex} --> {result}")
