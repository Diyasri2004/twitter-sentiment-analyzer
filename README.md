# 🐦 Twitter Sentiment Analysis — Sentiment140

A complete, end-to-end tweet sentiment classifier with three models and a Streamlit UI.

## 🏗️ Project Structure

```
twitter_sentiment/
│
├── data/                          ← Place dataset CSV here
│   └── training.1600000.processed.noemoticon.csv
│
├── models/                        ← Saved models (auto-created after training)
│   ├── logistic_regression.pkl
│   ├── naive_bayes.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── lstm_tokenizer.pkl
│   └── lstm_model.h5
│
├── src/                           ← Source modules
│   ├── __init__.py
│   ├── preprocess.py              ← Text cleaning pipeline
│   ├── data_loader.py             ← Dataset loading + preprocessing
│   ├── train_ml.py                ← Logistic Regression + Naive Bayes
│   ├── train_lstm.py              ← LSTM model (TensorFlow/Keras)
│   ├── visualize.py               ← Comparison charts
│   └── predict.py                 ← Unified prediction pipeline
│
├── notebooks/
│   └── sentiment_analysis_colab.ipynb   ← Self-contained Google Colab notebook
│
├── outputs/
│   └── plots/                     ← Confusion matrices, comparison charts
│
├── app.py                         ← Streamlit web UI
├── train.py                       ← Training entrypoint (CLI)
├── requirements.txt
└── README.md
```

---

## 📦 Dataset

**Sentiment140** — 1.6 million labelled tweets from Twitter.

| Label (raw) | Label (mapped) | Meaning  |
|:-----------:|:--------------:|:--------:|
| 0           | 0              | Negative |
| 4           | 1              | Positive |

Download from: https://www.kaggle.com/datasets/kazanova/sentiment140

Place the CSV file at: `data/training.1600000.processed.noemoticon.csv`

---

## ⚡ Quick Start — Local (VS Code)

### 1. Prerequisites

- Python 3.9 – 3.11 (TensorFlow 2.13 is not compatible with Python 3.12+)
- pip ≥ 22

### 2. Clone / download the project

```bash
git clone <repo-url>
cd twitter_sentiment
```

### 3. Create a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Download dataset

Download from Kaggle and place in `data/`:
```
data/training.1600000.processed.noemoticon.csv
```

### 6. Train models

```bash
# Full dataset (1.6M rows — ~20-40 min depending on hardware)
python train.py

# Faster: use a sample of 200K rows
python train.py --sample 200000

# Skip LSTM (quick ML-only test)
python train.py --sample 100000 --no-lstm
```

### 7. Launch the Streamlit UI

```bash
streamlit run app.py
```

Then open: http://localhost:8501

---

## ☁️ Google Colab

1. Upload the notebook `notebooks/sentiment_analysis_colab.ipynb` to Google Colab.
2. Enable GPU: *Runtime → Change runtime type → T4 GPU*
3. Run the **"Upload Dataset"** cell and follow instructions to upload via Kaggle API or manually.
4. Run all cells top-to-bottom.

The notebook is fully self-contained — all preprocessing, training, evaluation, and prediction code is inline.

---

## 🤖 Models

| Model               | Features         | Notes                                       |
|---------------------|-----------------|---------------------------------------------|
| Logistic Regression | TF-IDF (1-2 gram) | Fast, strong baseline, linear              |
| Naive Bayes         | TF-IDF (1-2 gram) | Very fast, probabilistic                   |
| LSTM                | Token sequences | Bidirectional LSTM, captures context       |

---

## 📊 Evaluation Metrics

For each model, the pipeline computes:

- **Accuracy** — overall correctness
- **Precision** — of predicted positives, how many are truly positive
- **Recall** — of all actual positives, how many were found
- **F1-Score** — harmonic mean of precision and recall
- **Confusion Matrix** — visualized as a seaborn heatmap
- **Classification Report** — full breakdown per class

---

## 🔮 Prediction API

```python
from src.predict import predict_sentiment

result = predict_sentiment(
    "I absolutely love this product!",
    model_name="LSTM"   # or 'Logistic Regression' / 'Naive Bayes'
)

print(result)
# {
#   'raw_text':   'I absolutely love this product!',
#   'clean_text': 'absolutely love product',
#   'model':      'LSTM',
#   'sentiment':  'Positive',
#   'label':      1,
#   'confidence': 94.73,
#   'emoji':      '😊'
# }
```

---

## 🖥️ Streamlit UI Features

- Text input box for typing or pasting a tweet
- Model selector dropdown (Logistic Regression / Naive Bayes / LSTM)
- "Analyze Sentiment" button
- Result card with: sentiment label, emoji (😊/😡), confidence gauge
- Preprocessing detail expander
- Batch analysis panel (one tweet per line)
- Quick-try example buttons

---

## 🛠️ Troubleshooting

| Problem | Solution |
|---------|---------|
| `FileNotFoundError: Dataset not found` | Check CSV is in `data/` with the correct filename |
| `FileNotFoundError: Model not found` | Run `python train.py` first |
| TensorFlow / CUDA errors on CPU | Normal — TF will use CPU automatically |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| Python 3.12 TF error | Downgrade to Python 3.10 or 3.11 |

---

## 📄 License

MIT — free to use, modify, and distribute.
