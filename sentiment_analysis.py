import pandas as pd
import numpy as np
import nltk
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# -----------------------------
# 1. Load Data
# -----------------------------
file_path = "Sentences_50Agree.txt"   # نفس الملف اللي استخدمتيه
data, labels = [], []

with open(file_path, "r", encoding="latin-1") as f:
    for line in f:
        if "@positive" in line:
            labels.append("positive")
            data.append(line.replace("@positive", "").strip())
        elif "@negative" in line:
            labels.append("negative")
            data.append(line.replace("@negative", "").strip())
        elif "@neutral" in line:
            labels.append("neutral")
            data.append(line.replace("@neutral", "").strip())

df = pd.DataFrame({"text": data, "label": labels})

# -----------------------------
# 2. Bag of Words
# -----------------------------
vectorizer = CountVectorizer(stop_words="english", token_pattern=r"[A-Za-z]+")
X_counts = vectorizer.fit_transform(df["text"])
df_counts = pd.DataFrame(X_counts.toarray(), columns=vectorizer.get_feature_names_out())

# -----------------------------
# 3. TF Calculation
# -----------------------------
tf_df = df_counts.copy()
total_words_per_doc = df_counts.sum(axis=1)
total_words_per_doc[total_words_per_doc == 0] = 1e-6  # Avoid division by zero

for col in tf_df.columns:
    tf_df[col] = tf_df[col] / total_words_per_doc

# -----------------------------
# 4. IDF Calculation
# -----------------------------
n_docs = df_counts.shape[0]
n_t = (df_counts > 0).sum(axis=0)  # number of docs containing the term
idf = np.log10(n_docs / (n_t + 1))  # add 1 to avoid division by zero
idf_df = pd.DataFrame(idf, index=df_counts.columns, columns=["idf"])

# -----------------------------
# 5. TF-IDF
# -----------------------------
tfidf_df = tf_df * idf.values
tfidf_df = tfidf_df.dropna()
df = df.loc[tfidf_df.index]

# -----------------------------
# 6. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    tfidf_df, df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# -----------------------------
# 7. Train Model
# -----------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# -----------------------------
# 8. Evaluate
# -----------------------------
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -----------------------------
# 9. Try New Sentence
# -----------------------------
def predict_sentiment(sentence):
    vec = vectorizer.transform([sentence])
    tf_vec = vec.toarray().astype(float)

    # TF
    total_words = tf_vec.sum()
    if total_words == 0:
        total_words = 1e-6
    tf_vec = tf_vec / total_words

    # TF-IDF
    tfidf_vec = tf_vec * idf.values.reshape(1, -1)

    return model.predict(tfidf_vec)[0]

# Example
print("\nTest sentence: 'I really love this product!' ->", predict_sentiment("I really love this product!"))
print("Test sentence: 'This movie was terrible and boring' ->", predict_sentiment("This movie was terrible and boring"))
import pickle

# Save model and vectorizer and idf
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

with open("idf.pkl", "wb") as f:
    pickle.dump(idf, f)
