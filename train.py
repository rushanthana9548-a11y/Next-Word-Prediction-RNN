"""
Next Word Prediction Using Recurrent Neural Network (SimpleRNN)
----------------------------------------------------------------
Trains a SimpleRNN language model on `next_word_prediction.csv`, saves the
trained Keras model and training accuracy plot, exports `tokenizer.json`,
and converts the model into TensorFlow.js LayersModel format in `model/`
for browser-only deployment (e.g., GitHub Pages).
"""

import argparse
import json
import os
import sys
import types

# Use Keras 2 (`tf_keras`) backend in TensorFlow 2.16+ so that
# `tensorflowjs.converters.save_keras_model` exports a 100% browser-compatible
# LayersModel (`batch_input_shape`, string `dtype`, standard layer configs).
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import matplotlib
if os.environ.get("HEADLESS_TRAIN") == "1":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.layers import Dense, Embedding, SimpleRNN
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


DATASET_PATH = "next_word_prediction.csv"
KERAS_MODEL_PATH = "next_word_rnn_model.h5"
TFJS_MODEL_DIR = "model"
TOKENIZER_JSON_PATH = "tokenizer.json"
ACCURACY_PLOT_PATH = "training_accuracy.png"

EMBEDDING_DIM = 128
RNN_UNITS = 128
EPOCHS = 100
BATCH_SIZE = 16
VALIDATION_SPLIT = 0.1
RANDOM_SEED = 42


def import_tensorflowjs():
    """Import tensorflowjs safely even when optional non-Keras backends are absent."""
    try:
        import tensorflowjs as tfjs
        return tfjs
    except ModuleNotFoundError as exc:
        # On Windows / Python 3.13, optional backends (TFDF, TF-Hub, JAX, Flax)
        # used only for SavedModel/JAX conversion may not have wheels installed.
        # Keras H5 -> TF.js conversion only needs tensorflow, tf_keras, h5py, six, numpy.
        optional_modules = [
            "tensorflow_decision_forests",
            "tensorflow_hub",
            "flax",
            "jax",
            "jaxlib",
            "jax.experimental",
            "jax.experimental.jax2tf",
        ]
        missing_name = getattr(exc, "name", "")
        if not any(missing_name == m or missing_name.startswith(m + ".") for m in optional_modules):
            raise
        for mod_name in optional_modules:
            sys.modules.setdefault(mod_name, types.ModuleType(mod_name))
        import tensorflowjs as tfjs
        return tfjs


def load_and_preprocess_texts(csv_path: str) -> list[str]:
    """Load `Text` column, remove missing/blank entries, and convert to lowercase."""
    df = pd.read_csv(csv_path)
    if "Text" not in df.columns:
        raise ValueError(f"Expected column 'Text' in {csv_path}, found: {list(df.columns)}")

    cleaned = (
        df["Text"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.lower()
    )
    texts = [line for line in cleaned.tolist() if line]
    if not texts:
        raise ValueError("No valid text rows found after preprocessing.")
    return texts


def build_ngram_dataset(texts: list[str]):
    """Fit Keras Tokenizer, build padded N-gram sequences, and split into X and y."""
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(texts)
    total_words = len(tokenizer.word_index) + 1

    input_sequences = []
    for line in texts:
        token_list = tokenizer.texts_to_sequences([line])[0]
        for i in range(1, len(token_list)):
            input_sequences.append(token_list[: i + 1])

    max_sequence_len = max(len(seq) for seq in input_sequences)
    padded_sequences = np.array(
        pad_sequences(input_sequences, maxlen=max_sequence_len, padding="pre"),
        dtype=np.int32,
    )

    X = padded_sequences[:, :-1]
    y = padded_sequences[:, -1]

    # Dataset rows are sorted alphabetically; shuffle deterministically so
    # `validation_split=0.1` evaluates across all sentence structures.
    rng = np.random.default_rng(RANDOM_SEED)
    indices = rng.permutation(len(X))
    X = X[indices]
    y = y[indices]

    return tokenizer, total_words, max_sequence_len, X, y


def build_simplernn_model(total_words: int, input_length: int) -> Sequential:
    """Create and compile the SimpleRNN next-word prediction model."""
    model = Sequential([
        Embedding(input_dim=total_words, output_dim=EMBEDDING_DIM, input_length=input_length),
        SimpleRNN(RNN_UNITS),
        Dense(total_words, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
        jit_compile=True,
    )
    return model


def save_training_plot(history, output_path: str, show_plot: bool = True) -> None:
    """Plot and save training & validation accuracy (and loss) curves."""
    epochs_range = range(1, len(history.history["accuracy"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs_range, history.history["accuracy"], label="Training Accuracy", color="#1d4ed8", linewidth=2)
    if "val_accuracy" in history.history:
        ax1.plot(epochs_range, history.history["val_accuracy"], label="Validation Accuracy", color="#0ea5e9", linewidth=2, linestyle="--")
    ax1.set_title("SimpleRNN Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs_range, history.history["loss"], label="Training Loss", color="#1e40af", linewidth=2)
    if "val_loss" in history.history:
        ax2.plot(epochs_range, history.history["val_loss"], label="Validation Loss", color="#38bdf8", linewidth=2, linestyle="--")
    ax2.set_title("SimpleRNN Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved training accuracy plot to: {output_path}")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def export_tokenizer_json(tokenizer: Tokenizer, max_sequence_len: int, output_path: str) -> None:
    """Export tokenizer vocabulary, word-index mapping, and preprocessing config to JSON."""
    ordered_words = [
        word for word, _ in sorted(tokenizer.word_index.items(), key=lambda item: item[1])
    ]
    payload = {
        "total_words": len(tokenizer.word_index) + 1,
        "max_sequence_len": int(max_sequence_len),
        "input_length": int(max_sequence_len - 1),
        "lower": bool(tokenizer.lower),
        "filters": tokenizer.filters,
        "split": tokenizer.split,
        "oov_token": tokenizer.oov_token,
        "vocabulary": ordered_words,
        "word_index": tokenizer.word_index,
        "index_word": {str(idx): word for word, idx in tokenizer.word_index.items()},
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Exported tokenizer metadata to: {output_path}")


def predict_next_word(model, tokenizer: Tokenizer, seed_text: str, max_sequence_len: int) -> tuple[str, float]:
    """Predict the next word and its probability for a given input string."""
    token_list = tokenizer.texts_to_sequences([seed_text.lower()])[0]
    if not token_list:
        return "", 0.0
    padded = pad_sequences([token_list], maxlen=max_sequence_len - 1, padding="pre")
    probs = model.predict(padded, verbose=0)[0]
    predicted_index = int(np.argmax(probs))
    predicted_word = tokenizer.index_word.get(predicted_index, "")
    return predicted_word, float(probs[predicted_index])


def main():
    parser = argparse.ArgumentParser(description="Train SimpleRNN Next Word Prediction model and export for TF.js.")
    parser.add_argument("--no-show", action="store_true", help="Save plot without displaying GUI window.")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(RANDOM_SEED)

    print("1. Loading and preprocessing dataset...")
    texts = load_and_preprocess_texts(DATASET_PATH)
    print(f"   Loaded {len(texts)} valid text samples.")

    print("2. Tokenizing and generating padded N-gram sequences...")
    tokenizer, total_words, max_sequence_len, X, y = build_ngram_dataset(texts)
    print(f"   Vocabulary size (total_words): {total_words}")
    print(f"   Max sequence length: {max_sequence_len} (input_length={max_sequence_len - 1})")
    print(f"   Training tensor shapes: X={X.shape}, y={y.shape}")

    print("3. Building SimpleRNN model...")
    model = build_simplernn_model(total_words=total_words, input_length=max_sequence_len - 1)
    model.summary()

    print(f"4. Training for {EPOCHS} epochs (batch_size={BATCH_SIZE}, validation_split={VALIDATION_SPLIT})...")
    history = model.fit(
        X,
        y,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        verbose=2,
    )

    final_acc = history.history["accuracy"][-1]
    final_val_acc = history.history["val_accuracy"][-1]
    print(f"   Final Training Accuracy: {final_acc:.4f} | Final Validation Accuracy: {final_val_acc:.4f}")

    show_plot = (not args.no_show) and (os.environ.get("HEADLESS_TRAIN") != "1")
    save_training_plot(history, ACCURACY_PLOT_PATH, show_plot=show_plot)

    print("5. Saving trained Keras model...")
    model.save(KERAS_MODEL_PATH)
    print(f"   Saved Keras model to: {KERAS_MODEL_PATH}")

    print("6. Exporting tokenizer and converting model to TensorFlow.js...")
    export_tokenizer_json(tokenizer, max_sequence_len, TOKENIZER_JSON_PATH)

    os.makedirs(TFJS_MODEL_DIR, exist_ok=True)
    tfjs = import_tensorflowjs()
    tfjs.converters.save_keras_model(model, TFJS_MODEL_DIR)
    print(f"   Exported TensorFlow.js model to: {TFJS_MODEL_DIR}/")

    print("7. Running quick Python sanity predictions...")
    test_sentences = [
        "A SimpleRNN model analyzes natural",
        "While developing software, the user",
        "Today, a machine learning model",
    ]
    for sentence in test_sentences:
        word, conf = predict_next_word(model, tokenizer, sentence, max_sequence_len)
        print(f"   '{sentence}' -> '{word}' ({conf:.2%})")


if __name__ == "__main__":
    main()
