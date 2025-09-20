# ===============================
# Sentiment Analysis Project
# ===============================

# 1️⃣ استدعاء المكتبات
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from nltk import pos_tag

# 2️⃣ تنزيل بيانات NLTK المطلوبة
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')

# 3️⃣ قراءة البيانات وفصل الملصقات
file_path = "Sentences_50Agree.txt"
data = []
labels = []

try:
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
except UnicodeDecodeError:
    data = []
    labels = []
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
print("أول 5 جمل في الداتا:\n", df.head(), "\n")

# 4️⃣ توكنز
df['tokens'] = df['text'].apply(word_tokenize)

# 5️⃣ إزالة Stopwords
stop_words = set(stopwords.words('english'))
def remove_stopwords(tokens):
    return [word for word in tokens if word.lower() not in stop_words]

df['tokens_no_stopwords'] = df['tokens'].apply(remove_stopwords)

# 6️⃣ Stemming
stemmer = PorterStemmer()
def stem_tokens(tokens):
    return [stemmer.stem(word) for word in tokens]

df['stemmed_tokens'] = df['tokens_no_stopwords'].apply(stem_tokens)

# 7️⃣ Lemmatization مع POS
lemmatizer = WordNetLemmatizer()

def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

def lemmatize_with_pos(tokens):
    pos_tags = pos_tag(tokens)
    lemmatized_tokens = []
    for word, tag in pos_tags:
        wntag = get_wordnet_pos(tag)
        lemmatized_tokens.append(lemmatizer.lemmatize(word, pos=wntag))
    return lemmatized_tokens

df['lemmatized_tokens'] = df['tokens_no_stopwords'].apply(lemmatize_with_pos)

# 8️⃣ POS tagging (اختياري للعرض)
df['pos_tags'] = df['tokens_no_stopwords'].apply(pos_tag)

# 9️⃣ تحويل التوكنز إلى نصوص مرة أخرى
df['lemmatized_text'] = df['lemmatized_tokens'].apply(lambda tokens: ' '.join(tokens))

df_processed = df[['lemmatized_text', 'label']].copy()

# 10️⃣ TF-IDF
vac = CountVectorizer()
X_counts = vac.fit_transform(df_processed['lemmatized_text'])
df_counts = pd.DataFrame(X_counts.toarray(), columns=vac.get_feature_names_out())

n = df_counts.shape[0]
n_t = (df_counts > 0).sum(axis=0)
idf = np.log10(n / (n_t + 1e-6))  # إضافة ثابت لتجنب القسمة على صفر
tfidf_df = df_counts * idf.values
tfidf_df = tfidf_df.fillna(0)

# 11️⃣ تقسيم البيانات وتدريب نموذج Logistic Regression
X_train, X_test, y_train, y_test = train_test_split(tfidf_df, df_processed["label"], test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# 12️⃣ عرض النتائج
results_df = pd.DataFrame({
    'Original Text': df.loc[X_test.index, 'text'],
    'Actual Sentiment': y_test,
    'Predicted Sentiment': y_pred
})

print("أول 5 نتائج:\n")
print(results_df.head())

# 13️⃣ WordCloud
text_all = " ".join(df["text"])
wordcloud = WordCloud(width=800, height=800, background_color="white").generate(text_all)

plt.figure(figsize=(8, 8))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.show()

