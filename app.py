"""
Streamlit Web Application: Next Word Prediction Using SimpleRNN
---------------------------------------------------------------
Loads the pre-trained Keras SimpleRNN model (`next_word_rnn_model.h5`) and
exported tokenizer (`tokenizer.json`) to perform real next-word prediction
with Top-5 confidence scores, counters, sample sentences, and history.
"""

from __future__ import annotations

from datetime import datetime
import html
import json
import os
from pathlib import Path
import time

# Match the Keras 2 (`tf_keras`) backend used to save `next_word_rnn_model.h5`
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import text_to_word_sequence


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "next_word_rnn_model.h5"
TOKENIZER_PATH = BASE_DIR / "tokenizer.json"
DATASET_PATH = BASE_DIR / "next_word_prediction.csv"
PLOT_PATH = BASE_DIR / "training_accuracy.png"

TOP_K = 5
MAX_HISTORY = 10

SAMPLE_SENTENCES = [
    "A SimpleRNN model analyzes natural",
    "While developing software, the user",
    "Today, a machine learning model",
    "a neural network during the development",
    "In a web",
]


st.set_page_config(
    page_title="Next Word Prediction Using RNN",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_academic_css() -> None:
    """Apply a clean, responsive blue-and-white academic theme."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #f3f7fd;
            color: #0f172a;
        }
        .block-container {
            max-width: 1120px;
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .hero-banner {
            background: linear-gradient(135deg, #1e3a8a 0%, #1d4ed8 60%, #0284c7 100%);
            color: #ffffff;
            padding: 1.75rem 2rem;
            border-radius: 16px;
            box-shadow: 0 10px 28px rgba(30, 58, 138, 0.18);
            margin-bottom: 1.5rem;
        }
        .hero-top {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.65rem;
        }
        .hero-badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.28);
            font-size: 0.8rem;
            font-weight: 600;
        }
        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 4px 12px;
            border-radius: 999px;
            background: #ffffff;
            color: #1e3a8a;
            font-size: 0.8rem;
            font-weight: 700;
        }
        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #10b981;
            display: inline-block;
        }
        .hero-banner h1 {
            margin: 0 0 0.4rem 0;
            font-size: clamp(1.5rem, 3vw, 2.2rem);
            font-weight: 700;
            color: #ffffff;
        }
        .hero-banner p {
            margin: 0;
            color: rgba(255, 255, 255, 0.92);
            font-size: 0.98rem;
            line-height: 1.55;
        }
        .hero-banner code {
            background: rgba(255, 255, 255, 0.18);
            color: #ffffff;
            padding: 2px 7px;
            border-radius: 5px;
            font-size: 0.88em;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: #ffffff;
            border: 1px solid #dbe6f5 !important;
            border-radius: 16px !important;
            padding: 1.25rem 1.35rem !important;
            box-shadow: 0 8px 24px rgba(30, 58, 138, 0.07);
            margin-bottom: 1rem;
        }
        .section-title {
            color: #1e3a8a;
            font-size: 1.15rem;
            font-weight: 700;
            margin: 0 0 0.75rem 0;
        }
        .counter-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin: 0.4rem 0 0.9rem 0;
        }
        .counter-pill {
            display: inline-block;
            background: #eff6ff;
            border: 1px solid #dbeafe;
            color: #1e3a8a;
            font-size: 0.8rem;
            font-weight: 600;
            padding: 3px 10px;
            border-radius: 999px;
        }
        .prediction-hero {
            background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
            border: 1.5px solid #93c5fd;
            border-radius: 12px;
            padding: 1.25rem;
            text-align: center;
            margin-bottom: 1rem;
        }
        .prediction-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #1d4ed8;
            margin-bottom: 4px;
        }
        .prediction-word {
            font-size: clamp(1.75rem, 3vw, 2.3rem);
            font-weight: 800;
            color: #1e3a8a;
            word-break: break-word;
        }
        .prediction-conf {
            font-size: 0.92rem;
            color: #475569;
            margin-top: 4px;
        }
        .phrase-preview {
            background: #f8fafc;
            border: 1px solid #dbe6f5;
            border-radius: 8px;
            padding: 0.75rem 0.95rem;
            font-size: 0.96rem;
            color: #0f172a;
            margin-bottom: 1rem;
        }
        .phrase-highlight {
            background: #dbeafe;
            color: #1e3a8a;
            font-weight: 700;
            padding: 1px 7px;
            border-radius: 5px;
        }
        .cand-row {
            background: #fbfdff;
            border: 1px solid #dbe6f5;
            border-radius: 10px;
            padding: 0.55rem 0.85rem;
            margin-bottom: 0.5rem;
        }
        .cand-row.is-top {
            background: #eff6ff;
            border-color: #93c5fd;
        }
        .cand-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 5px;
            font-size: 0.92rem;
        }
        .cand-rank {
            background: #dbeafe;
            color: #1d4ed8;
            font-size: 0.75rem;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 999px;
            margin-right: 8px;
        }
        .cand-word {
            font-weight: 600;
            color: #0f172a;
        }
        .cand-prob {
            font-weight: 700;
            color: #1d4ed8;
        }
        .cand-bar-bg {
            width: 100%;
            height: 6px;
            background: #e2e8f0;
            border-radius: 999px;
            overflow: hidden;
        }
        .cand-bar-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #1d4ed8 0%, #38bdf8 100%);
        }
        .arch-card {
            background: #eff6ff;
            border: 1px solid #dbeafe;
            border-radius: 12px;
            padding: 1rem 1.1rem;
            height: 100%;
        }
        .arch-step {
            display: inline-block;
            background: #1d4ed8;
            color: #ffffff;
            font-size: 0.75rem;
            font-weight: 800;
            padding: 2px 9px;
            border-radius: 999px;
            margin-bottom: 0.45rem;
        }
        .arch-card h4 {
            margin: 0 0 0.35rem 0;
            color: #1e3a8a;
            font-size: 1rem;
        }
        .arch-card p {
            margin: 0;
            color: #475569;
            font-size: 0.88rem;
            line-height: 1.5;
        }
        .stButton > button {
            border-radius: 10px;
            font-weight: 600;
            border: 1px solid #dbe6f5;
            background-color: #fbfdff;
            color: #1e3a8a;
        }
        .stButton > button:hover {
            border-color: #93c5fd;
            background-color: #eff6ff;
            color: #1d4ed8;
        }
        .stButton > button[kind="primary"],
        [data-testid="stBaseButton-primary"] {
            background-color: #1d4ed8 !important;
            border-color: #1d4ed8 !important;
            color: #ffffff !important;
            box-shadow: 0 6px 16px rgba(29, 78, 216, 0.24);
        }
        .stButton > button[kind="primary"]:hover,
        [data-testid="stBaseButton-primary"]:hover {
            background-color: #1e40af !important;
            border-color: #1e40af !important;
            color: #ffffff !important;
        }
        @media (max-width: 768px) {
            .hero-banner {
                padding: 1.25rem 1.2rem;
            }
            [data-testid="stVerticalBlockBorderWrapper"] {
                padding: 1rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading trained SimpleRNN model and tokenizer...")
def load_model_and_tokenizer():
    """Load the saved Keras SimpleRNN model and exported tokenizer JSON."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model file not found: {MODEL_PATH}")
    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(f"Tokenizer metadata file not found: {TOKENIZER_PATH}")

    with TOKENIZER_PATH.open("r", encoding="utf-8") as f:
        tok_config = json.load(f)

    model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)
    return model, tok_config


def preprocess_input_text(raw_text: str, tok_config: dict):
    """Preprocess text identically to `train.py` and `script.js`."""
    filters = tok_config.get("filters", '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n')
    lower = bool(tok_config.get("lower", True))
    split = tok_config.get("split", " ")
    word_index = tok_config["word_index"]
    input_length = int(tok_config["input_length"])

    words = text_to_word_sequence(raw_text, filters=filters, lower=lower, split=split)

    known_tokens = []
    unknown_words = []
    for word in words:
        if word in word_index:
            known_tokens.append(int(word_index[word]))
        else:
            unknown_words.append(word)

    padded = pad_sequences([known_tokens], maxlen=input_length, padding="pre", truncating="pre")
    return words, known_tokens, unknown_words, padded


def predict_top_k(model, tok_config: dict, raw_text: str, top_k: int = TOP_K) -> dict:
    """Run actual SimpleRNN forward pass and return Top-K next-word predictions."""
    words, known_tokens, unknown_words, padded = preprocess_input_text(raw_text, tok_config)
    t0 = time.perf_counter()
    probs = model.predict(padded, verbose=0)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    index_word = tok_config["index_word"]
    candidates = []
    for idx in range(1, len(probs)):
        word = index_word.get(str(idx))
        if word:
            candidates.append({"word": word, "prob": float(probs[idx])})

    candidates.sort(key=lambda item: item["prob"], reverse=True)
    top_predictions = candidates[:top_k]

    return {
        "input_text": raw_text.strip(),
        "words": words,
        "known_count": len(known_tokens),
        "unknown_words": unknown_words,
        "used_baseline": len(known_tokens) == 0,
        "top_predictions": top_predictions,
        "elapsed_ms": elapsed_ms,
        "timestamp": datetime.now().strftime("%I:%M:%S %p"),
    }


def init_session_state() -> None:
    """Initialize Streamlit session state keys safely."""
    if "sentence_input" not in st.session_state:
        st.session_state["sentence_input"] = ""
    if "latest_result" not in st.session_state:
        st.session_state["latest_result"] = None
    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "validation_error" not in st.session_state:
        st.session_state["validation_error"] = ""


def record_prediction(model, tok_config: dict, text: str) -> None:
    """Validate text, execute SimpleRNN inference, and store result + history."""
    st.session_state["validation_error"] = ""
    if not text or not text.strip():
        st.session_state["validation_error"] = (
            "Please enter a sentence or phrase before predicting the next word."
        )
        return

    filters = tok_config.get("filters", '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n')
    lower = bool(tok_config.get("lower", True))
    split = tok_config.get("split", " ")
    tokens = text_to_word_sequence(text, filters=filters, lower=lower, split=split)
    if not tokens:
        st.session_state["validation_error"] = (
            "Please include at least one alphabetic word (punctuation alone cannot be predicted)."
        )
        return

    result = predict_top_k(model, tok_config, text, top_k=TOP_K)
    st.session_state["latest_result"] = result

    best = result["top_predictions"][0]
    history_entry = {
        "sentence": result["input_text"],
        "word": best["word"],
        "confidence": f"{best['prob'] * 100:.2f}%",
        "time": result["timestamp"],
    }
    st.session_state["history"].insert(0, history_entry)
    st.session_state["history"] = st.session_state["history"][:MAX_HISTORY]


def on_sample_click(sample_text: str, model, tok_config: dict) -> None:
    """Populate input with a sample sentence and run prediction immediately."""
    st.session_state["sentence_input"] = sample_text
    record_prediction(model, tok_config, sample_text)


def on_history_click(sentence: str, model, tok_config: dict) -> None:
    """Load a sentence from prediction history and re-run prediction."""
    st.session_state["sentence_input"] = sentence
    record_prediction(model, tok_config, sentence)


def on_clear_all() -> None:
    """Reset sentence input, validation message, prediction output, and history."""
    st.session_state["sentence_input"] = ""
    st.session_state["latest_result"] = None
    st.session_state["history"] = []
    st.session_state["validation_error"] = ""


def on_clear_history() -> None:
    """Clear only recorded prediction history."""
    st.session_state["history"] = []


def main() -> None:
    inject_academic_css()
    init_session_state()

    try:
        model, tok_config = load_model_and_tokenizer()
    except Exception as exc:
        st.error(f"Failed to load SimpleRNN model or tokenizer: {exc}")
        st.stop()

    vocab_size = len(tok_config["word_index"])
    input_length = int(tok_config["input_length"])

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-top">
                <span class="hero-badge">Deep Learning Academic Project · Streamlit App</span>
                <span class="status-badge"><span class="status-dot"></span>SimpleRNN Model Ready ({vocab_size} words)</span>
            </div>
            <h1>Next Word Prediction Using RNN</h1>
            <p>
                Interactive Python &amp; TensorFlow/Keras web application powered by the trained
                <strong>SimpleRNN</strong> neural network (<code>Embedding(128) → SimpleRNN(128) → Dense Softmax</code>).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.1, 0.9], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown(
                f'<div class="section-title">Enter Input Sentence <span class="counter-pill" style="float:right;">{vocab_size} words · max {input_length} input tokens</span></div>',
                unsafe_allow_html=True,
            )

            st.text_area(
                "Input sentence",
                key="sentence_input",
                height=130,
                placeholder="Type a partial sentence here (e.g., A SimpleRNN model analyzes natural)...",
                label_visibility="collapsed",
            )

            current_text = st.session_state["sentence_input"]
            word_count = len(current_text.strip().split()) if current_text.strip() else 0
            char_count = len(current_text)

            st.markdown(
                f"""
                <div class="counter-row">
                    <span class="counter-pill">{word_count} {"word" if word_count == 1 else "words"}</span>
                    <span class="counter-pill">{char_count} {"character" if char_count == 1 else "characters"}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("**Sample sentences:**")
            sample_cols = st.columns(2)
            for idx, sample in enumerate(SAMPLE_SENTENCES):
                with sample_cols[idx % 2]:
                    st.button(
                        sample,
                        key=f"sample_btn_{idx}",
                        width="stretch",
                        on_click=on_sample_click,
                        args=(sample, model, tok_config),
                    )

            st.write("")
            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                predict_clicked = st.button(
                    "Predict Next Word",
                    type="primary",
                    width="stretch",
                )
            with btn_col2:
                st.button(
                    "Clear All",
                    width="stretch",
                    on_click=on_clear_all,
                )

            if predict_clicked:
                with st.spinner("Running SimpleRNN inference..."):
                    record_prediction(model, tok_config, st.session_state["sentence_input"])

            if st.session_state["validation_error"]:
                st.error(st.session_state["validation_error"])

    with right_col:
        with st.container(border=True):
            result = st.session_state["latest_result"]

            if result is None:
                st.markdown('<div class="section-title">Prediction Result</div>', unsafe_allow_html=True)
                st.info(
                    "Enter a partial sentence or click any sample sentence button to view the predicted next word, confidence score, and Top 5 probabilities."
                )
            else:
                best = result["top_predictions"][0]
                best_word = best["word"]
                best_conf = f"{best['prob'] * 100:.2f}%"

                st.markdown(
                    f'<div class="section-title">Prediction Result <span class="counter-pill" style="float:right;">{result["elapsed_ms"]:.1f} ms</span></div>',
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f"""
                    <div class="prediction-hero">
                        <div class="prediction-label">Top Predicted Next Word</div>
                        <div class="prediction-word">{html.escape(best_word)}</div>
                        <div class="prediction-conf">Confidence: <strong>{best_conf}</strong></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.caption("Copy Predicted Word (use the copy button on the right):")
                st.code(best_word, language=None)

                escaped_prefix = html.escape(result["input_text"])
                escaped_word = html.escape(best_word)
                st.markdown(
                    f"""
                    <div class="phrase-preview">
                        <strong>Completed Phrase Preview:</strong><br/>
                        {escaped_prefix} <span class="phrase-highlight">{escaped_word}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("**Top 5 Next-Word Predictions**")
                for rank, item in enumerate(result["top_predictions"], start=1):
                    pct = item["prob"] * 100.0
                    bar_width = max(2.0, min(100.0, pct))
                    top_cls = "cand-row is-top" if rank == 1 else "cand-row"
                    st.markdown(
                        f"""
                        <div class="{top_cls}">
                            <div class="cand-header">
                                <span><span class="cand-rank">#{rank}</span><span class="cand-word">{html.escape(item["word"])}</span></span>
                                <span class="cand-prob">{pct:.2f}%</span>
                            </div>
                            <div class="cand-bar-bg">
                                <div class="cand-bar-fill" style="width: {bar_width:.1f}%;"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                if result["used_baseline"]:
                    unique_unk = ", ".join(dict.fromkeys(result["unknown_words"]))
                    st.warning(
                        f'None of the entered words ({unique_unk}) are in the {vocab_size}-word training vocabulary. '
                        'Showing the SimpleRNN model\'s baseline prediction; include words like "model", "neural", '
                        '"python", or "data" for context-specific results.'
                    )
                elif result["unknown_words"]:
                    unique_unk = ", ".join(dict.fromkeys(result["unknown_words"]))
                    st.warning(
                        f"Ignored out-of-vocabulary word(s): {unique_unk}. Prediction used the remaining known words."
                    )

    # Prediction History Section
    with st.container(border=True):
        hist_col1, hist_col2 = st.columns([4, 1])
        with hist_col1:
            hist_count = len(st.session_state["history"])
            st.markdown(
                f'<div class="section-title">Prediction History <span class="counter-pill">{hist_count} {"entry" if hist_count == 1 else "entries"}</span></div>',
                unsafe_allow_html=True,
            )
        with hist_col2:
            st.button(
                "Clear History",
                width="stretch",
                disabled=hist_count == 0,
                on_click=on_clear_history,
            )

        if not st.session_state["history"]:
            st.info("No predictions yet. Run a prediction or click a sample sentence to record history.")
        else:
            hist_cols = st.columns(2)
            for idx, entry in enumerate(st.session_state["history"]):
                with hist_cols[idx % 2]:
                    label = f'{entry["word"]} ({entry["confidence"]}) · {entry["time"]} — "{entry["sentence"]}"'
                    st.button(
                        label,
                        key=f"hist_btn_{idx}",
                        width="stretch",
                        on_click=on_history_click,
                        args=(entry["sentence"], model, tok_config),
                    )

    # Model Architecture & Dataset Info Section
    with st.container(border=True):
        st.markdown('<div class="section-title">Model Architecture &amp; Pipeline</div>', unsafe_allow_html=True)
        a1, a2, a3 = st.columns(3)
        with a1:
            st.markdown(
                """
                <div class="arch-card">
                    <span class="arch-step">01</span>
                    <h4>Text Preprocessing</h4>
                    <p>Lowercasing, punctuation filtering, N-gram sequence generation, and pre-padding matched identically with training.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with a2:
            st.markdown(
                """
                <div class="arch-card">
                    <span class="arch-step">02</span>
                    <h4>SimpleRNN Network</h4>
                    <p>Embedding(128) → SimpleRNN(128) → Dense Softmax trained with Adam &amp; sparse categorical crossentropy for 100 epochs.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with a3:
            st.markdown(
                f"""
                <div class="arch-card">
                    <span class="arch-step">03</span>
                    <h4>Saved Model Inference</h4>
                    <p>Executes directly against <code>{MODEL_PATH.name}</code> and <code>{TOKENIZER_PATH.name}</code> ({vocab_size} words, dataset: {DATASET_PATH.name}).</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if PLOT_PATH.exists():
            with st.expander("View Training Accuracy & Loss Graph"):
                st.image(str(PLOT_PATH), caption="SimpleRNN 100-Epoch Training & Validation Curves", width="stretch")


if __name__ == "__main__":
    main()
