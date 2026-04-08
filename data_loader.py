"""
data_loader.py
--------------
Loads and prepares the Sentiment140 dataset for training.
Dataset source: https://www.kaggle.com/datasets/kazanova/sentiment140
"""

import os
import pandas as pd
from src.preprocess import preprocess_text


def load_sentiment140(filepath: str, sample_size: int = None) -> pd.DataFrame:
    """
    Load the Sentiment140 CSV dataset.

    The CSV has no header; columns are:
        0: sentiment (0 = negative, 4 = positive)
        1: tweet_id
        2: date
        3: query
        4: user
        5: text

    Args:
        filepath (str): Path to the CSV file.
        sample_size (int, optional): Number of rows to sample (for faster dev/testing).

    Returns:
        pd.DataFrame: DataFrame with columns ['sentiment', 'text'].
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'.\n"
            "Please download from: https://www.kaggle.com/datasets/kazanova/sentiment140\n"
            "and place 'training.1600000.processed.noemoticon.csv' inside the 'data/' folder."
        )

    print(f"[INFO] Loading dataset from: {filepath}")
    df = pd.read_csv(
        filepath,
        encoding='latin-1',
        header=None,
        names=['sentiment', 'tweet_id', 'date', 'query', 'user', 'text']
    )

    # Keep only relevant columns
    df = df[['sentiment', 'text']].copy()

    # Convert labels: 0 → 0 (negative), 4 → 1 (positive)
    df['sentiment'] = df['sentiment'].map({0: 0, 4: 1})

    # Drop rows with missing values
    df.dropna(subset=['sentiment', 'text'], inplace=True)

    # Optional: sample a subset for faster iteration
    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
        print(f"[INFO] Sampled {sample_size} rows for faster training.")

    print(f"[INFO] Dataset loaded: {len(df)} rows | "
          f"Positive: {df['sentiment'].sum()} | Negative: {(df['sentiment']==0).sum()}")

    return df


def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply text preprocessing to the full dataset.

    Args:
        df (pd.DataFrame): Raw DataFrame with 'text' column.

    Returns:
        pd.DataFrame: DataFrame with added 'clean_text' column.
    """
    print("[INFO] Preprocessing tweets... (this may take a few minutes)")
    df = df.copy()
    df['clean_text'] = df['text'].apply(preprocess_text)

    # Drop rows where preprocessing resulted in empty strings
    before = len(df)
    df = df[df['clean_text'].str.strip().str.len() > 0].reset_index(drop=True)
    print(f"[INFO] Preprocessing complete. Dropped {before - len(df)} empty rows.")

    return df
