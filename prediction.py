import pickle
import string
from nltk.corpus import stopwords
import nltk

nltk.download('stopwords')

model = pickle.load(open("spam_model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

def clean_text(text):
    text = text.lower()
    text = "".join([c for c in text if c not in string.punctuation])
    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]
    return " ".join(words)

def predict_email(text):
    text = clean_text(text)
    text = [text]
    
    vector = tfidf.transform(text)
    result = model.predict(vector)

    if result[0] == 1:
        print("\n🚨 This is a SPAM email!")
    else:
        print("\n✅ This is NOT spam (HAM).")

while True:
    mail = input("\nEnter email text (or type exit): ")
    
    if mail.lower() == "exit":
        break
        
    predict_email(mail)
