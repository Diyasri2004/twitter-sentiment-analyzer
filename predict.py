"""
predict.py
----------
Unified prediction pipeline that works with Logistic Regression,
Naive Bayes, and LSTM models.
"""

import os
import numpy as np
import joblib

from preprocess import preprocess_text
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model as keras_load_model


# ── Default paths (relative to project root) ───────────────────────────────────
MODELS_DIR = 'models'

MODEL_PATHS = {
    'Logistic Regression': os.path.join(MODELS_DIR, 'logistic_regression.pkl'),
    'Naive Bayes':         os.path.join(MODELS_DIR, 'naive_bayes.pkl'),
    'LSTM':                os.path.join(MODELS_DIR, 'lstm_model.h5'),
}

TFIDF_PATH    = os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl')
TOKENIZER_PATH = os.path.join(MODELS_DIR, 'lstm_tokenizer.pkl')

MAX_SEQ_LENGTH = 100   # Must match training config


# ── Loaders (lazy-loaded once) ─────────────────────────────────────────────────
_cache = {}


def _load_tfidf():
    if 'tfidf' not in _cache:
        if not os.path.exists(TFIDF_PATH):
            raise FileNotFoundError(f"TF-IDF vectorizer not found at '{TFIDF_PATH}'. Run training first.")
        _cache['tfidf'] = joblib.load(TFIDF_PATH)
    return _cache['tfidf']


def _load_tokenizer():
    if 'tokenizer' not in _cache:
        if not os.path.exists(TOKENIZER_PATH):
            raise FileNotFoundError(f"LSTM tokenizer not found at '{TOKENIZER_PATH}'. Run training first.")
        _cache['tokenizer'] = joblib.load(TOKENIZER_PATH)
    return _cache['tokenizer']


def _load_ml_model(name: str):
    key = f'model_{name}'
    if key not in _cache:
        path = MODEL_PATHS[name]
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model '{name}' not found at '{path}'. Run training first.")
        _cache[key] = joblib.load(path)
    return _cache[key]


def _load_lstm():
    if 'lstm' not in _cache:
        path = MODEL_PATHS['LSTM']
        if not os.path.exists(path):
            raise FileNotFoundError(f"LSTM model not found at '{path}'. Run training first.")
        _cache['lstm'] = keras_load_model(path)
    return _cache['lstm']


# ── Main prediction function ───────────────────────────────────────────────────

def predict_sentiment(text: str, model_name: str = 'Logistic Regression') -> dict:
    """
    Classify a raw tweet string using the selected model.

    Args:
        text (str): Raw tweet text (will be preprocessed internally).
        model_name (str): One of 'Logistic Regression', 'Naive Bayes', 'LSTM'.

    Returns:
        dict with keys:
            - raw_text      (str)  : Original input.
            - clean_text    (str)  : Preprocessed version.
            - model         (str)  : Model name used.
            - sentiment     (str)  : 'Positive' or 'Negative'.
            - label         (int)  : 1 = Positive, 0 = Negative.
            - confidence    (float): Probability of predicted class (0.0 – 1.0).
            - emoji         (str)  : '😊' or '😡'.
    """
    if model_name not in MODEL_PATHS:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Choose from: {list(MODEL_PATHS.keys())}"
        )

    # Preprocess
    clean = preprocess_text(text)

    if model_name in ('Logistic Regression', 'Naive Bayes'):
        vectorizer = _load_tfidf()
        model      = _load_ml_model(model_name)

        features  = vectorizer.transform([clean])
        label     = int(model.predict(features)[0])

        # Confidence: probability of predicted class
        proba        = model.predict_proba(features)[0]
        confidence   = float(proba[label])

    else:  # LSTM
        tokenizer = _load_tokenizer()
        model     = _load_lstm()

        seq       = tokenizer.texts_to_sequences([clean])
        padded    = pad_sequences(seq, maxlen=MAX_SEQ_LENGTH, padding='post', truncating='post')
        prob      = float(model.predict(padded, verbose=0)[0][0])
        label     = 1 if prob >= 0.5 else 0
        confidence = prob if label == 1 else 1.0 - prob

    sentiment = 'Positive' if label == 1 else 'Negative'
    emoji     = '😊' if label == 1 else '😡'

    return {
        'raw_text':   text,
        'clean_text': clean,
        'model':      model_name,
        'sentiment':  sentiment,
        'label':      label,
        'confidence': round(confidence * 100, 2),   # percentage
        'emoji':      emoji,
    }


def batch_predict(texts: list, model_name: str = 'Logistic Regression') -> list:
    """
    Run prediction on a list of tweet strings.

    Args:
        texts (list[str]): List of raw tweet strings.
        model_name (str): Model to use.

    Returns:
        list[dict]: List of prediction result dicts.
    """
    return [predict_sentiment(t, model_name) for t in texts]
