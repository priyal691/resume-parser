# preprocess.py
import re
import nltk
from nltk.corpus import stopwords

# Make sure stopwords are available
try:
    stopwords.words("english")
except:
    nltk.download("stopwords")

STOPWORDS = set(stopwords.words("english"))

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)

    # Normalize
    text = text.replace("\r", " ").replace("\n", " ").lower()

    # Remove URLs and emails
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", " ", text)

    # Remove numbers
    text = re.sub(r"\d+", " ", text)

    # Remove punctuation and non letters
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove stopwords and extra spaces
    words = [w for w in text.split() if w and w not in STOPWORDS]
    return " ".join(words)
