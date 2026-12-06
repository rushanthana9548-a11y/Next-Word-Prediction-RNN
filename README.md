# Next Word Prediction Using RNN

An academic deep learning project that trains a **SimpleRNN** next-word prediction model in Python (TensorFlow/Keras) and provides **two deployment options** from the same trained model:

1. **GitHub Pages Static Web App** (`index.html`, `style.css`, `script.js`, `model/`) powered by **TensorFlow.js** directly in the browser.
2. **Streamlit Python Web App** (`app.py`) powered by the saved Keras SimpleRNN model (`next_word_rnn_model.h5`).

## Project Overview

- **Model Architecture**: `Embedding(128)` → `SimpleRNN(128)` → `Dense(vocab_size, activation='softmax')`
- **Training Setup**: Adam optimizer, `sparse_categorical_crossentropy` loss, `100` epochs, batch size `16`, validation split `0.1`
- **Dataset**: `next_word_prediction.csv` (`Text` column, 6,000 sentences)
- **Browser Execution**: TensorFlow.js (`@tensorflow/tfjs@4.22.0`) loads `./model/model.json` and `./tokenizer.json` directly on the client.
- **Web Features**:
  - Top 5 next-word predictions with individual confidence percentages and probability bars
  - Live word and character counters
  - Interactive sample sentence buttons
  - Prediction history with local persistence and one-click re-prediction
  - Copy Prediction button, Clear All reset, and Light/Dark mode toggle
  - Responsive academic blue-and-white interface for desktop and mobile

## Project File Structure

```text
Next-Word-Prediction-RNN/
├── next_word_prediction.csv   # Training dataset (Text column)
├── train.py                   # Python training, plotting, tokenizer & TF.js export
├── app.py                     # Streamlit Python web application
├── next_word_rnn_model.h5     # Saved Keras SimpleRNN model
├── training_accuracy.png      # Training & validation accuracy/loss plot
├── tokenizer.json             # Exported vocabulary, word_index, and max_sequence_len
├── model/                     # TensorFlow.js converted model (model.json + .bin)
├── index.html                 # GitHub Pages static web interface
├── style.css                  # Blue-and-white theme styles
├── script.js                  # Browser preprocessing & TensorFlow.js prediction
├── requirements.txt           # Python dependencies
├── .gitignore                 # Ignored temporary/environment files
└── README.md                  # Documentation & local/deployment instructions
```

## Running Locally

### 1. Train & Export the Model (Python)

Install dependencies:

```bash
pip install -r requirements.txt
```

> **Note (Windows / Python 3.13):** If `pip install tensorflowjs` fails due to optional non-Keras backends (`tensorflow-decision-forests`), install `tensorflow` and `tf_keras` first and then `pip install --no-deps tensorflowjs==4.22.0`. `train.py` handles optional backend imports cleanly during Keras-to-TF.js conversion.

Run training and model conversion:

```bash
python train.py
```

This generates:
- `next_word_rnn_model.h5`
- `training_accuracy.png`
- `tokenizer.json`
- `model/model.json` and `model/group1-shard1of1.bin`

### 2. Run the Streamlit Web Application Locally

Ensure dependencies are installed (`pip install -r requirements.txt`), then start Streamlit from the project root:

```bash
streamlit run app.py
```

Streamlit will open the local app (typically at `http://localhost:8501`), using `next_word_rnn_model.h5` and `tokenizer.json` directly.

### 3. Run the Static TensorFlow.js Website Locally (GitHub Pages Preview)

Because browsers block `fetch()` requests to local JSON/model files over `file://`, start a local static server from the project root:

```bash
python -m http.server 8000
```

Then open `http://localhost:8000` in your browser.

## Deploying to GitHub Pages

1. Push all project files (including `index.html`, `style.css`, `script.js`, `tokenizer.json`, and the `model/` folder) to a GitHub repository.
2. Open **Settings → Pages** in your GitHub repository.
3. Under **Build and deployment**, select **Deploy from a branch**, choose your branch (e.g. `main`) and `/ (root)`, and click **Save**.
4. Once published, open `https://<your-username>.github.io/<repo-name>/` to test the live client-side application.
