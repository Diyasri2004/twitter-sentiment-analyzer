"""
train_ml.py
-----------
Trains Logistic Regression and Naive Bayes models using TF-IDF features.
Saves models and vectorizer using joblib.
"""

import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)


def build_tfidf_features(X_train, X_test, max_features: int = 50000):
    """
    Fit TF-IDF vectorizer on training data and transform both splits.

    Args:
        X_train: Training text series.
        X_test: Test text series.
        max_features (int): Max vocabulary size.

    Returns:
        tuple: (vectorizer, X_train_tfidf, X_test_tfidf)
    """
    print(f"[INFO] Building TF-IDF features (max_features={max_features})...")
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),       # Unigrams + bigrams
        min_df=2,
        sublinear_tf=True         # Apply log normalization
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print(f"[INFO] TF-IDF matrix shape — Train: {X_train_tfidf.shape}, Test: {X_test_tfidf.shape}")
    return vectorizer, X_train_tfidf, X_test_tfidf


def evaluate_model(model, X_test, y_test, model_name: str, save_plot_path: str = None):
    """
    Evaluate a trained model and print/save metrics.

    Args:
        model: Trained sklearn model.
        X_test: Test features.
        y_test: True labels.
        model_name (str): Display name for logs.
        save_plot_path (str, optional): Path to save confusion matrix plot.

    Returns:
        dict: Dictionary with accuracy, precision, recall, f1.
    """
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='binary')
    rec  = recall_score(y_test, y_pred, average='binary')
    f1   = f1_score(y_test, y_pred, average='binary')
    cm   = confusion_matrix(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"  {model_name} — Evaluation Results")
    print(f"{'='*50}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    print(f"\n  Classification Report:\n")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

    # Plot confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['Negative', 'Positive'],
        yticklabels=['Negative', 'Positive'],
        ax=ax
    )
    ax.set_title(f'{model_name} — Confusion Matrix', fontsize=14, fontweight='bold')
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_xlabel('Predicted', fontsize=12)
    plt.tight_layout()

    if save_plot_path:
        os.makedirs(os.path.dirname(save_plot_path), exist_ok=True)
        plt.savefig(save_plot_path, dpi=150)
        print(f"[INFO] Confusion matrix saved to: {save_plot_path}")
    plt.show()

    return {'model': model_name, 'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}


def train_logistic_regression(X_train, y_train):
    """
    Train a Logistic Regression classifier.

    Args:
        X_train: Training TF-IDF matrix.
        y_train: Training labels.

    Returns:
        Trained LogisticRegression model.
    """
    print("[INFO] Training Logistic Regression...")
    model = LogisticRegression(
        max_iter=1000,
        C=1.0,
        solver='lbfgs',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    print("[INFO] Logistic Regression training complete.")
    return model


def train_naive_bayes(X_train, y_train):
    """
    Train a Multinomial Naive Bayes classifier.

    Args:
        X_train: Training TF-IDF matrix.
        y_train: Training labels.

    Returns:
        Trained MultinomialNB model.
    """
    print("[INFO] Training Naive Bayes (MultinomialNB)...")
    model = MultinomialNB(alpha=0.1)
    model.fit(X_train, y_train)
    print("[INFO] Naive Bayes training complete.")
    return model


def run_ml_training(df, models_dir: str = 'models', plots_dir: str = 'outputs/plots'):
    """
    Full ML training pipeline: split → TF-IDF → train LR + NB → evaluate → save.

    Args:
        df (pd.DataFrame): Preprocessed DataFrame with 'clean_text' and 'sentiment'.
        models_dir (str): Directory to save trained models.
        plots_dir (str): Directory to save evaluation plots.

    Returns:
        list[dict]: List of evaluation metric dicts for each model.
    """
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    X = df['clean_text']
    y = df['sentiment']

    # Train-test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[INFO] Train size: {len(X_train)} | Test size: {len(X_test)}")

    # TF-IDF features
    vectorizer, X_train_tfidf, X_test_tfidf = build_tfidf_features(X_train, X_test)

    results = []

    # --- Logistic Regression ---
    lr_model = train_logistic_regression(X_train_tfidf, y_train)
    lr_metrics = evaluate_model(
        lr_model, X_test_tfidf, y_test,
        model_name='Logistic Regression',
        save_plot_path=os.path.join(plots_dir, 'cm_logistic_regression.png')
    )
    results.append(lr_metrics)
    joblib.dump(lr_model, os.path.join(models_dir, 'logistic_regression.pkl'))
    print(f"[INFO] Logistic Regression model saved.")

    # --- Naive Bayes ---
    nb_model = train_naive_bayes(X_train_tfidf, y_train)
    nb_metrics = evaluate_model(
        nb_model, X_test_tfidf, y_test,
        model_name='Naive Bayes',
        save_plot_path=os.path.join(plots_dir, 'cm_naive_bayes.png')
    )
    results.append(nb_metrics)
    joblib.dump(nb_model, os.path.join(models_dir, 'naive_bayes.pkl'))
    print(f"[INFO] Naive Bayes model saved.")

    # --- Save vectorizer (shared by both ML models) ---
    joblib.dump(vectorizer, os.path.join(models_dir, 'tfidf_vectorizer.pkl'))
    print(f"[INFO] TF-IDF vectorizer saved.")

    return results, X_test, y_test
