"""
preprocess.py
-------------
Text preprocessing pipeline for Twitter Sentiment Analysis.
Handles cleaning, tokenization, stopword removal, and lemmatization.
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# Download required NLTK resources (safe to call multiple times)
def download_nltk_resources():
    resources = ['stopwords', 'wordnet', 'omw-1.4', 'punkt']
    for r in resources:
        try:
            nltk.download(r, quiet=True)
        except Exception as e:
            print(f"Warning: could not download {r}: {e}")

download_nltk_resources()

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))


def preprocess_text(text: str) -> str:
    """
    Full preprocessing pipeline for a single tweet.

    Steps:
        1. Lowercase
        2. Remove URLs
        3. Remove @mentions
        4. Remove hashtags (keep word, drop #)
        5. Remove punctuation
        6. Remove numbers
        7. Remove extra whitespace
        8. Remove stopwords
        9. Lemmatize

    Args:
        text (str): Raw tweet string.

    Returns:
        str: Cleaned and processed tweet string.
    """
    if not isinstance(text, str):
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove URLs (http, https, www)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

    # 3. Remove @mentions
    text = re.sub(r'@\w+', '', text)

    # 4. Remove hashtag symbol (keep the word)
    text = re.sub(r'#(\w+)', r'\1', text)

    # 5. Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # 6. Remove numbers
    text = re.sub(r'\d+', '', text)

    # 7. Remove extra whitespace
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)

    # 8. Tokenize, remove stopwords, and lemmatize
    tokens = text.split()
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words and len(word) > 1
    ]

    return ' '.join(tokens)
