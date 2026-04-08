"""
train_lstm.py
-------------
Trains an LSTM-based deep learning model for tweet sentiment classification.
Uses Keras Tokenizer for sequence encoding and padding.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, LSTM, Dense, Dropout, SpatialDropout1D, Bidirectional
)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import joblib


# ── Hyperparameters ────────────────────────────────────────────────────────────
MAX_VOCAB_SIZE  = 30000   # Vocabulary size
MAX_SEQ_LENGTH  = 100     # Max tweet token length after padding
EMBEDDING_DIM   = 128     # Embedding vector size
LSTM_UNITS      = 128     # Number of LSTM units
DROPOUT_RATE    = 0.3
BATCH_SIZE      = 256
EPOCHS          = 5       # Increase for better accuracy (costs time)
# ──────────────────────────────────────────────────────────────────────────────


def build_sequences(X_train, X_test, max_vocab: int = MAX_VOCAB_SIZE, max_len: int = MAX_SEQ_LENGTH):
    """
    Tokenize text and convert to padded integer sequences.

    Args:
        X_train: Training text series.
        X_test: Test text series.
        max_vocab (int): Maximum vocabulary size.
        max_len (int): Maximum sequence length (longer sequences are truncated).

    Returns:
        tuple: (tokenizer, X_train_seq, X_test_seq)
    """
    print(f"[INFO] Tokenizing sequences (vocab={max_vocab}, max_len={max_len})...")
    tokenizer = Tokenizer(num_words=max_vocab, oov_token='<OOV>')
    tokenizer.fit_on_texts(X_train)

    X_train_seq = tokenizer.texts_to_sequences(X_train)
    X_test_seq  = tokenizer.texts_to_sequences(X_test)

    X_train_pad = pad_sequences(X_train_seq, maxlen=max_len, padding='post', truncating='post')
    X_test_pad  = pad_sequences(X_test_seq,  maxlen=max_len, padding='post', truncating='post')

    print(f"[INFO] Sequence shapes — Train: {X_train_pad.shape}, Test: {X_test_pad.shape}")
    return tokenizer, X_train_pad, X_test_pad


def build_lstm_model(vocab_size: int, embedding_dim: int = EMBEDDING_DIM,
                     lstm_units: int = LSTM_UNITS, max_len: int = MAX_SEQ_LENGTH) -> Sequential:
    """
    Build the LSTM model architecture.

    Architecture:
        Embedding → SpatialDropout → Bidirectional LSTM → Dropout → Dense(64) → Dense(1)

    Args:
        vocab_size (int): Number of unique tokens (vocabulary size).
        embedding_dim (int): Dimension of the word embeddings.
        lstm_units (int): Number of LSTM cells.
        max_len (int): Input sequence length.

    Returns:
        Compiled Keras Sequential model.
    """
    model = Sequential([
        # Embedding layer: maps integer tokens to dense vectors
        Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            input_length=max_len,
            name='embedding'
        ),
        # Spatial dropout on embeddings (drops entire token vectors, not individual elements)
        SpatialDropout1D(0.2, name='spatial_dropout'),

        # Bidirectional LSTM: learns context from both directions
        Bidirectional(
            LSTM(lstm_units, dropout=0.2, recurrent_dropout=0.2),
            name='bi_lstm'
        ),

        # Fully-connected hidden layer
        Dense(64, activation='relu', name='dense_hidden'),
        Dropout(DROPOUT_RATE, name='dropout'),

        # Output layer: sigmoid → binary probability
        Dense(1, activation='sigmoid', name='output')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    model.summary()
    return model


def plot_training_history(history, save_path: str = None):
    """
    Plot training vs validation accuracy and loss curves.

    Args:
        history: Keras History object.
        save_path (str, optional): Path to save the figure.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy', marker='o')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy', marker='s')
    ax1.set_title('LSTM — Accuracy over Epochs', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Accuracy')
    ax1.legend(); ax1.grid(True, alpha=0.3)

    # Loss
    ax2.plot(history.history['loss'], label='Train Loss', marker='o', color='tomato')
    ax2.plot(history.history['val_loss'], label='Val Loss', marker='s', color='darkorange')
    ax2.set_title('LSTM — Loss over Epochs', fontsize=13, fontweight='bold')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss')
    ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"[INFO] Training history plot saved to: {save_path}")
    plt.show()


def evaluate_lstm(model, X_test_pad, y_test, plots_dir: str = 'outputs/plots'):
    """
    Evaluate LSTM model and display metrics + confusion matrix.

    Args:
        model: Trained Keras model.
        X_test_pad: Padded test sequences (numpy array).
        y_test: True labels.
        plots_dir (str): Directory to save plots.

    Returns:
        dict: Evaluation metrics.
    """
    print("[INFO] Evaluating LSTM model...")
    y_prob = model.predict(X_test_pad, batch_size=512, verbose=0).flatten()
    y_pred = (y_prob >= 0.5).astype(int)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='binary')
    rec  = recall_score(y_test, y_pred, average='binary')
    f1   = f1_score(y_test, y_pred, average='binary')
    cm   = confusion_matrix(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"  LSTM — Evaluation Results")
    print(f"{'='*50}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    print(f"\n  Classification Report:\n")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Purples',
        xticklabels=['Negative', 'Positive'],
        yticklabels=['Negative', 'Positive'], ax=ax
    )
    ax.set_title('LSTM — Confusion Matrix', fontsize=14, fontweight='bold')
    ax.set_ylabel('Actual'); ax.set_xlabel('Predicted')
    plt.tight_layout()

    save_path = os.path.join(plots_dir, 'cm_lstm.png')
    os.makedirs(plots_dir, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Confusion matrix saved to: {save_path}")
    plt.show()

    return {'model': 'LSTM', 'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}


def run_lstm_training(df, models_dir: str = 'models', plots_dir: str = 'outputs/plots'):
    """
    Full LSTM training pipeline: split → tokenize → build → train → evaluate → save.

    Args:
        df (pd.DataFrame): Preprocessed DataFrame with 'clean_text' and 'sentiment'.
        models_dir (str): Directory to save model files.
        plots_dir (str): Directory to save plots.

    Returns:
        dict: Evaluation metrics for LSTM.
    """
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    X = df['clean_text'].values
    y = df['sentiment'].values

    # Train-test split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[INFO] Train size: {len(X_train)} | Test size: {len(X_test)}")

    # Tokenize and pad sequences
    tokenizer, X_train_pad, X_test_pad = build_sequences(X_train, X_test)

    # Save tokenizer (needed for prediction)
    joblib.dump(tokenizer, os.path.join(models_dir, 'lstm_tokenizer.pkl'))
    print("[INFO] LSTM tokenizer saved.")

    # Build model
    vocab_size = min(MAX_VOCAB_SIZE, len(tokenizer.word_index) + 1)
    model = build_lstm_model(vocab_size)

    # Callbacks
    early_stop = EarlyStopping(
        monitor='val_loss', patience=2, restore_best_weights=True, verbose=1
    )
    checkpoint_path = os.path.join(models_dir, 'lstm_best.h5')
    checkpoint = ModelCheckpoint(
        checkpoint_path, monitor='val_accuracy',
        save_best_only=True, verbose=1
    )

    # Train
    print(f"[INFO] Training LSTM for up to {EPOCHS} epochs (batch_size={BATCH_SIZE})...")
    history = model.fit(
        X_train_pad, y_train,
        validation_split=0.1,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop, checkpoint],
        verbose=1
    )

    # Plot training history
    plot_training_history(
        history,
        save_path=os.path.join(plots_dir, 'lstm_training_history.png')
    )

    # Save final model
    final_model_path = os.path.join(models_dir, 'lstm_model.h5')
    model.save(final_model_path)
    print(f"[INFO] LSTM model saved to: {final_model_path}")

    # Evaluate
    lstm_metrics = evaluate_lstm(model, X_test_pad, y_test, plots_dir)

    return lstm_metrics
