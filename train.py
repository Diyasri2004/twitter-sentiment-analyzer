"""
train.py
--------
Main training entrypoint. Run this script to:
  1. Load and preprocess the Sentiment140 dataset
  2. Train Logistic Regression + Naive Bayes (TF-IDF)
  3. Train LSTM (Keras/TensorFlow)
  4. Evaluate all models and plot comparison charts
  5. Save all models to the 'models/' directory

Usage:
    python train.py                          # Full 1.6M dataset
    python train.py --sample 200000          # Use 200K rows (faster)
    python train.py --sample 50000 --no-lstm # Skip LSTM (debug mode)
"""

import argparse
import os
import sys

# Make sure src/ is importable when running from project root
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import load_sentiment140, preprocess_dataset
from src.train_ml    import run_ml_training
from src.train_lstm  import run_lstm_training
from src.visualize   import plot_model_comparison, print_summary_table


# ── Paths ──────────────────────────────────────────────────────────────────────
DATASET_PATH = os.path.join('data', 'training.1600000.processed.noemoticon.csv')
MODELS_DIR   = 'models'
PLOTS_DIR    = os.path.join('outputs', 'plots')


def parse_args():
    parser = argparse.ArgumentParser(description='Train Twitter Sentiment Analysis models.')
    parser.add_argument(
        '--sample', type=int, default=None,
        help='Number of rows to sample from dataset (default: full dataset).'
    )
    parser.add_argument(
        '--no-lstm', action='store_true',
        help='Skip LSTM training (useful for quick testing).'
    )
    parser.add_argument(
        '--data', type=str, default=DATASET_PATH,
        help=f'Path to dataset CSV (default: {DATASET_PATH}).'
    )
    return parser.parse_args()


def main():
    args = parse_args()
    all_results = []

    print("\n" + "=" * 60)
    print("  Twitter Sentiment Analysis — Training Pipeline")
    print("=" * 60)

    # ── 1. Load dataset ────────────────────────────────────────────
    df = load_sentiment140(args.data, sample_size=args.sample)

    # ── 2. Preprocess ──────────────────────────────────────────────
    df = preprocess_dataset(df)

    # ── 3. Train ML models ─────────────────────────────────────────
    ml_results, _, _ = run_ml_training(df, models_dir=MODELS_DIR, plots_dir=PLOTS_DIR)
    all_results.extend(ml_results)

    # ── 4. Train LSTM ──────────────────────────────────────────────
    if not args.no_lstm:
        lstm_result = run_lstm_training(df, models_dir=MODELS_DIR, plots_dir=PLOTS_DIR)
        all_results.append(lstm_result)
    else:
        print("\n[INFO] Skipping LSTM training (--no-lstm flag set).")

    # ── 5. Summary + comparison chart ─────────────────────────────
    print_summary_table(all_results)
    plot_model_comparison(
        all_results,
        save_path=os.path.join(PLOTS_DIR, 'model_comparison.png')
    )

    print("\n✅ Training complete! All models saved to:", MODELS_DIR)
    print("   Run `streamlit run app.py` to launch the UI.\n")


if __name__ == '__main__':
    main()
