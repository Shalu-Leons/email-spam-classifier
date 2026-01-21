import pandas as pd
import nltk
import string
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download('stopwords')

def clean_text(text):
    text = text.lower()
    text = "".join([c for c in text if c not in string.punctuation])
    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]
    return " ".join(words)

def preprocess_data():
    df = pd.read_csv("spam.csv", encoding="latin-1")
    
    df = df[['v1','v2']]
    df.columns = ['label','message']

    df['message'] = df['message'].apply(clean_text)

    tfidf = TfidfVectorizer()
    X = tfidf.fit_transform(df['message'])
    y = df['label'].map({'ham':0,'spam':1})

    return X, y, tfidf
