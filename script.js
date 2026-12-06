"use strict";

const MODEL_URL = "./model/model.json";
const TOKENIZER_URL = "./tokenizer.json";

let rnnModel = null;
let tokenizerConfig = null;
let filterRegex = null;

const elements = {
  modelStatus: document.getElementById("modelStatus"),
  modelStatusText: document.getElementById("modelStatusText"),
  vocabInfo: document.getElementById("vocabInfo"),
  sentenceInput: document.getElementById("sentenceInput"),
  predictBtn: document.getElementById("predictBtn"),
  clearBtn: document.getElementById("clearBtn"),
  loadingIndicator: document.getElementById("loadingIndicator"),
  errorBox: document.getElementById("errorBox"),
  resultPlaceholder: document.getElementById("resultPlaceholder"),
  resultContent: document.getElementById("resultContent"),
  predictedWord: document.getElementById("predictedWord"),
  predictedConfidence: document.getElementById("predictedConfidence"),
  completedSentence: document.getElementById("completedSentence"),
  topCandidates: document.getElementById("topCandidates"),
  unknownWarning: document.getElementById("unknownWarning"),
  inferenceMeta: document.getElementById("inferenceMeta"),
};

function escapeRegExp(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function buildFilterRegex(filters) {
  const escaped = Array.from(filters).map(escapeRegExp).join("");
  return new RegExp(`[${escaped}]`, "g");
}

function setStatus(state, message) {
  elements.modelStatus.classList.remove("status-loading", "status-ready", "status-error");
  elements.modelStatus.classList.add(`status-${state}`);
  elements.modelStatusText.textContent = message;
}

function showError(message) {
  elements.errorBox.textContent = message;
  elements.errorBox.hidden = false;
}

function clearError() {
  elements.errorBox.textContent = "";
  elements.errorBox.hidden = true;
}

function setLoading(isLoading) {
  elements.loadingIndicator.hidden = !isLoading;
  elements.predictBtn.disabled = isLoading || !rnnModel || !tokenizerConfig;
  elements.clearBtn.disabled = isLoading;
}

/**
 * Preprocess input text identically to Keras `Tokenizer.texts_to_sequences`:
 * 1. Lowercase (if `lower` is true)
 * 2. Replace filter punctuation characters with a single space
 * 3. Split on `split` delimiter and drop empty tokens
 * 4. Map known tokens via `word_index` (skipping unknown words)
 * 5. Truncate/pre-pad with 0s to `input_length` (`max_sequence_len - 1`)
 */
function preprocessText(rawText) {
  let processed = rawText;
  if (tokenizerConfig.lower) {
    processed = processed.toLowerCase();
  }
  if (filterRegex) {
    processed = processed.replace(filterRegex, " ");
  }

  const delimiter = tokenizerConfig.split || " ";
  const words = processed.split(delimiter).filter((w) => w.length > 0);

  const knownTokens = [];
  const unknownWords = [];

  for (const word of words) {
    if (Object.prototype.hasOwnProperty.call(tokenizerConfig.word_index, word)) {
      knownTokens.push(tokenizerConfig.word_index[word]);
    } else {
      unknownWords.push(word);
    }
  }

  const inputLength = tokenizerConfig.input_length;
  const trimmed =
    knownTokens.length > inputLength
      ? knownTokens.slice(knownTokens.length - inputLength)
      : knownTokens.slice();

  const padded = new Array(Math.max(0, inputLength - trimmed.length)).fill(0).concat(trimmed);

  return {
    words,
    knownTokens,
    unknownWords,
    paddedSequence: padded,
  };
}

function renderPredictionResult(rawText, topPredictions, unknownWords, elapsedMs) {
  const best = topPredictions[0];

  elements.resultPlaceholder.hidden = true;
  elements.resultContent.hidden = false;

  elements.predictedWord.textContent = best.word;
  elements.predictedConfidence.textContent = `${(best.prob * 100).toFixed(2)}%`;
  elements.inferenceMeta.textContent = `${elapsedMs.toFixed(1)} ms`;

  // Safely build completed phrase preview without innerHTML injection
  elements.completedSentence.textContent = "";
  const prefixSpan = document.createTextNode(`${rawText.trim()} `);
  const predictedSpan = document.createElement("span");
  predictedSpan.className = "preview-highlight";
  predictedSpan.textContent = best.word;
  elements.completedSentence.appendChild(prefixSpan);
  elements.completedSentence.appendChild(predictedSpan);

  elements.topCandidates.textContent = "";
  for (const item of topPredictions) {
    const li = document.createElement("li");
    li.className = "candidate-item";

    const wordEl = document.createElement("span");
    wordEl.className = "candidate-word";
    wordEl.textContent = item.word;

    const probEl = document.createElement("span");
    probEl.className = "candidate-prob";
    probEl.textContent = `${(item.prob * 100).toFixed(2)}%`;

    const track = document.createElement("div");
    track.className = "candidate-bar-track";
    const fill = document.createElement("div");
    fill.className = "candidate-bar-fill";
    fill.style.width = `${Math.max(2, Math.min(100, item.prob * 100)).toFixed(1)}%`;
    track.appendChild(fill);

    li.appendChild(wordEl);
    li.appendChild(probEl);
    li.appendChild(track);
    elements.topCandidates.appendChild(li);
  }

  if (unknownWords.length > 0) {
    const uniqueUnknown = Array.from(new Set(unknownWords));
    elements.unknownWarning.textContent =
      `Ignored out-of-vocabulary word(s): ${uniqueUnknown.join(", ")}. Prediction used the remaining known words.`;
    elements.unknownWarning.hidden = false;
  } else {
    elements.unknownWarning.textContent = "";
    elements.unknownWarning.hidden = true;
  }
}

async function handlePredict() {
  clearError();

  if (!rnnModel || !tokenizerConfig) {
    showError("The TensorFlow.js SimpleRNN model is still loading. Please wait a moment.");
    return;
  }

  const rawText = elements.sentenceInput.value;
  if (!rawText || !rawText.trim()) {
    showError("Please enter a sentence or phrase before predicting the next word.");
    elements.sentenceInput.focus();
    return;
  }

  const { words, knownTokens, unknownWords, paddedSequence } = preprocessText(rawText);

  if (words.length === 0) {
    showError("Please include at least one alphabetic word (punctuation alone cannot be predicted).");
    elements.sentenceInput.focus();
    return;
  }

  if (knownTokens.length === 0) {
    showError(
      `None of the entered words (${words.join(", ")}) appear in the trained vocabulary. Try words like "model", "python", "neural", or a sample prompt above.`
    );
    return;
  }

  setLoading(true);
  // Yield a frame so the loading indicator paints before synchronous tensor ops
  await new Promise((resolve) => requestAnimationFrame(resolve));

  try {
    const t0 = performance.now();
    const probabilities = tf.tidy(() => {
      const inputTensor = tf.tensor2d([paddedSequence], [1, tokenizerConfig.input_length], "int32");
      const outputTensor = rnnModel.predict(inputTensor);
      return outputTensor.dataSync();
    });
    const elapsedMs = performance.now() - t0;

    const candidates = [];
    for (let idx = 1; idx < probabilities.length; idx += 1) {
      const word = tokenizerConfig.index_word[String(idx)];
      if (word) {
        candidates.push({ word, prob: probabilities[idx] });
      }
    }

    candidates.sort((a, b) => b.prob - a.prob);
    const topPredictions = candidates.slice(0, 3);

    if (topPredictions.length === 0) {
      showError("No valid vocabulary prediction could be produced.");
      return;
    }

    renderPredictionResult(rawText, topPredictions, unknownWords, elapsedMs);
  } catch (err) {
    console.error("Prediction failed:", err);
    showError(`Prediction failed: ${err.message || "Unexpected TensorFlow.js error."}`);
  } finally {
    setLoading(false);
  }
}

function handleClear() {
  clearError();
  elements.sentenceInput.value = "";
  elements.resultContent.hidden = true;
  elements.resultPlaceholder.hidden = false;
  elements.unknownWarning.hidden = true;
  elements.inferenceMeta.textContent = "Browser Inference";
  elements.sentenceInput.focus();
}

async function initApp() {
  try {
    if (typeof tf === "undefined") {
      throw new Error("TensorFlow.js failed to load from CDN. Please check your internet connection.");
    }

    const tokResponse = await fetch(TOKENIZER_URL);
    if (!tokResponse.ok) {
      throw new Error(`Failed to load ${TOKENIZER_URL} (HTTP ${tokResponse.status}).`);
    }
    tokenizerConfig = await tokResponse.json();
    filterRegex = buildFilterRegex(tokenizerConfig.filters || "!\"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n");

    rnnModel = await tf.loadLayersModel(MODEL_URL);

    // Warm up the SimpleRNN WebGL/CPU kernels once so first click feels instant
    tf.tidy(() => {
      const warmup = tf.zeros([1, tokenizerConfig.input_length], "int32");
      rnnModel.predict(warmup);
    });

    const vocabCount = Object.keys(tokenizerConfig.word_index).length;
    elements.vocabInfo.textContent = `${vocabCount} words · max ${tokenizerConfig.input_length} input tokens`;
    setStatus("ready", "SimpleRNN Model Ready");
    elements.predictBtn.disabled = false;
  } catch (err) {
    console.error("Initialization error:", err);
    setStatus("error", "Model Load Failed");
    const isFileProtocol = window.location.protocol === "file:";
    const hint = isFileProtocol
      ? " Browsers block fetch() over file:// URLs. Serve this folder via a local HTTP server (e.g., `python -m http.server`) or GitHub Pages."
      : "";
    showError(`Unable to initialize browser model: ${err.message}${hint}`);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  elements.predictBtn.addEventListener("click", handlePredict);
  elements.clearBtn.addEventListener("click", handleClear);

  elements.sentenceInput.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      handlePredict();
    }
  });

  document.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      elements.sentenceInput.value = btn.getAttribute("data-sample") || "";
      clearError();
      if (rnnModel && tokenizerConfig) {
        handlePredict();
      }
    });
  });

  initApp();
});
