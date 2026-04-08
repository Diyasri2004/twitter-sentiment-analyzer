import os
import sys
import streamlit as st
import plotly.graph_objects as go

# Ensure project root is on Python path
sys.path.insert(0, os.path.dirname(__file__))

from predict import predict_sentiment, MODEL_PATHS

# ── Page config ─────────────────────────────────────────
st.set_page_config(
    page_title='Tweet Sentiment Analyzer',
    page_icon='🐦',
    layout='centered',
)

# ── PERMANENT DARK THEME ────────────────────────────────
st.markdown("""
    <style>
    .stApp {
        background-color: #0e1117;
    }

    h1, h2, h3, h4, h5, h6, p, div, span, label {
        color: white !important;
    }

    .stTextArea textarea {
        background-color: #1e1e1e;
        color: white !important;
    }

    .stButton>button {
        background-color: #ff4b4b;
        color: white;
        border-radius: 8px;
    }

    section[data-testid="stSidebar"] {
        background-color: #161a23 !important;
    }

    section[data-testid="stSidebar"] * {
        color: white !important;
    }

    div[data-testid="stAlert"] {
        border-radius: 10px;
        font-size: 0.95rem;
    }
    </style>
""", unsafe_allow_html=True)

# ── HEADER ─────────────────────────────────────────────
st.markdown("# 🐦 Tweet Sentiment Analyzer")
st.markdown("Classify tweets as **Positive** or **Negative**")
st.markdown("---")

# ── SIDEBAR ────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    st.markdown("Choose which model to use for prediction.")

    model_choice = st.selectbox(
        label="Select Model",
        options=list(MODEL_PATHS.keys()),
        index=0
    )

    st.markdown("---")

    # Model Info Section
    st.markdown("### 📊 Model Info")

    model_info = {
        'Logistic Regression': 'Classical ML • TF-IDF + n-grams • Very fast inference',
        'Naive Bayes': 'Probabilistic ML • TF-IDF features • Extremely fast',
        'LSTM': 'Deep Learning • LSTM • Understands context',
    }

    st.info(model_info[model_choice])

    st.markdown("---")

    # Dataset Section
    st.markdown("**Dataset:** [Sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140)")
    st.caption("1.6M tweets • 50% positive • 50% negative")

# ── INPUT ──────────────────────────────────────────────
st.markdown("### 📝 Enter a Tweet")

col1, col2 = st.columns([4, 1])

with col1:
    text = st.text_area(
        "",
        placeholder="e.g. I love this product 😍",
        height=100
    )

with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    analyze = st.button("🔍 Analyze", use_container_width=True)

# ── FUNCTION ───────────────────────────────────────────
def confidence_gauge(conf, sentiment):
    color = '#28a745' if sentiment == 'Positive' else '#dc3545'

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=conf,
        number={'suffix': '%'},
        gauge={'axis': {'range': [0, 100]}, 'bar': {'color': color}}
    ))

    fig.update_layout(height=200)
    return fig

# ── ANALYSIS ───────────────────────────────────────────
if analyze and text.strip():
    result = predict_sentiment(text, model_choice)

    st.markdown("### 📊 Result")

    col1, col2 = st.columns([1.5, 1])

    with col1:
        st.markdown(f"""
        <div style="text-align:center;">
            <h1>{result['emoji']}</h1>
            <h3>{result['sentiment']}</h3>
            <p>Confidence: <b>{result['confidence']}%</b></p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.plotly_chart(confidence_gauge(result['confidence'], result['sentiment']))

elif analyze:
    st.warning("Enter text first!")

# ── FOOTER ─────────────────────────────────────────────
st.markdown("---")
st.caption("Built with ❤️ using Streamlit")