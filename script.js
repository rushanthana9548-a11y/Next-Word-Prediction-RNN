"use strict";

const MODEL_URL = "./model/model.json";
const TOKENIZER_URL = "./tokenizer.json";
const TOP_K_PREDICTIONS = 5;
const MAX_HISTORY_ITEMS = 10;
const THEME_STORAGE_KEY = "rnn_theme_v1";
const HISTORY_STORAGE_KEY = "rnn_prediction_history_v1";

let rnnModel = null;
let tokenizerConfig = null;
let filterRegex = null;
let lastPredictedWord = "";
let copyFeedbackTimer = null;
let predictionHistory = [];

const elements = {
  modelStatus: document.getElementById("modelStatus"),
  modelStatusText: document.getElementById("modelStatusText"),
  themeToggle: document.getElementById("themeToggle"),
  themeIcon: document.getElementById("themeIcon"),
  themeLabel: document.getElementById("themeLabel"),
  vocabInfo: document.getElementById("vocabInfo"),
  sentenceInput: document.getElementById("sentenceInput"),
  wordCount: document.getElementById("wordCount"),
  charCount: document.getElementById("charCount"),
  predictBtn: document.getElementById("predictBtn"),
  clearAllBtn: document.getElementById("clearAllBtn"),
  copyBtn: document.getElementById("copyBtn"),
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
  historyCount: document.getElementById("historyCount"),
  clearHistoryBtn: document.getElementById("clearHistoryBtn"),
  historyEmpty: document.getElementById("historyEmpty"),
  historyList: document.getElementById("historyList"),
};

function escapeRegExp(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function buildFilterRegex(filters) {
  const escaped = Array.from(filters).map(escapeRegExp).join("");
  return new RegExp(`[${escaped}]`, "g");
}

function safeStorageGet(key) {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeStorageSet(key, value) {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // Ignore storage quota or privacy-mode errors
  }
}

function safeStorageRemove(key) {
  try {
    window.localStorage.removeItem(key);
  } catch {
    // Ignore storage errors
  }
}

function applyTheme(theme) {
  const resolved = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", resolved);
  const isDark = resolved === "dark";
  elements.themeToggle.setAttribute("aria-pressed", String(isDark));
  elements.themeToggle.setAttribute("aria-label", isDark ? "Switch to light mode" : "Switch to dark mode");
  elements.themeIcon.innerHTML = isDark ? "&#9728;" : "&#9790;";
  elements.themeLabel.textContent = isDark ? "Light Mode" : "Dark Mode";
}

function initTheme() {
  const saved = safeStorageGet(THEME_STORAGE_KEY);
  if (saved === "dark" || saved === "light") {
    applyTheme(saved);
  } else {
    applyTheme("light");
  }
}

function toggleTheme() {
  const current = document.documentElement.getAttribute("data-theme");
  const next = current === "dark" ? "light" : "dark";
  applyTheme(next);
  safeStorageSet(THEME_STORAGE_KEY, next);
}

function updateCounters() {
  const text = elements.sentenceInput.value;
  const trimmed = text.trim();
  const words = trimmed ? trimmed.split(/\s+/).length : 0;
  const chars = text.length;
  elements.wordCount.textContent = `${words} ${words === 1 ? "word" : "words"}`;
  elements.charCount.textContent = `${chars} ${chars === 1 ? "character" : "characters"}`;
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
  elements.clearAllBtn.disabled = isLoading;
}

function resetCopyButton() {
  if (copyFeedbackTimer) {
    clearTimeout(copyFeedbackTimer);
    copyFeedbackTimer = null;
  }
  elements.copyBtn.classList.remove("copied");
  elements.copyBtn.textContent = "Copy Prediction";
  elements.copyBtn.disabled = !lastPredictedWord;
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

function loadHistory() {
  const raw = safeStorageGet(HISTORY_STORAGE_KEY);
  if (!raw) {
    predictionHistory = [];
    return;
  }
  try {
    const parsed = JSON.parse(raw);
    predictionHistory = Array.isArray(parsed) ? parsed.slice(0, MAX_HISTORY_ITEMS) : [];
  } catch {
    predictionHistory = [];
  }
}

function saveHistory() {
  safeStorageSet(HISTORY_STORAGE_KEY, JSON.stringify(predictionHistory));
}

function renderHistory() {
  const count = predictionHistory.length;
  elements.historyCount.textContent = `${count} ${count === 1 ? "entry" : "entries"}`;
  elements.clearHistoryBtn.disabled = count === 0;

  if (count === 0) {
    elements.historyEmpty.hidden = false;
    elements.historyList.hidden = true;
    elements.historyList.textContent = "";
    return;
  }

  elements.historyEmpty.hidden = true;
  elements.historyList.hidden = false;
  elements.historyList.textContent = "";

  for (const entry of predictionHistory) {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "history-item";
    btn.title = "Click to load this sentence and re-predict";

    const topRow = document.createElement("div");
    topRow.className = "history-item-top";

    const badge = document.createElement("span");
    badge.className = "history-prediction-badge";
    badge.textContent = `${entry.word} (${entry.confidence})`;

    const timeEl = document.createElement("span");
    timeEl.className = "history-time";
    timeEl.textContent = entry.time;

    const sentenceEl = document.createElement("div");
    sentenceEl.className = "history-sentence";
    sentenceEl.textContent = entry.sentence;

    topRow.appendChild(badge);
    topRow.appendChild(timeEl);
    btn.appendChild(topRow);
    btn.appendChild(sentenceEl);

    btn.addEventListener("click", () => {
      elements.sentenceInput.value = entry.sentence;
      updateCounters();
      clearError();
      if (rnnModel && tokenizerConfig) {
        handlePredict();
      }
    });

    li.appendChild(btn);
    elements.historyList.appendChild(li);
  }
}

function addHistoryEntry(sentence, word, confidenceText) {
  const now = new Date();
  const timeLabel = now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

  predictionHistory.unshift({
    sentence: sentence.trim(),
    word,
    confidence: confidenceText,
    time: timeLabel,
  });

  if (predictionHistory.length > MAX_HISTORY_ITEMS) {
    predictionHistory = predictionHistory.slice(0, MAX_HISTORY_ITEMS);
  }

  saveHistory();
  renderHistory();
}

function clearHistoryOnly() {
  predictionHistory = [];
  safeStorageRemove(HISTORY_STORAGE_KEY);
  renderHistory();
}

function renderPredictionResult(rawText, topPredictions, unknownWords, usedBaseline, elapsedMs) {
  const best = topPredictions[0];
  const bestConfText = `${(best.prob * 100).toFixed(2)}%`;

  lastPredictedWord = best.word;
  resetCopyButton();

  elements.resultPlaceholder.hidden = true;
  elements.resultContent.hidden = false;

  elements.predictedWord.textContent = best.word;
  elements.predictedConfidence.textContent = bestConfText;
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
  topPredictions.forEach((item, index) => {
    const li = document.createElement("li");
    li.className = index === 0 ? "candidate-item is-top" : "candidate-item";

    const rankEl = document.createElement("span");
    rankEl.className = "candidate-rank";
    rankEl.textContent = `#${index + 1}`;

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

    li.appendChild(rankEl);
    li.appendChild(wordEl);
    li.appendChild(probEl);
    li.appendChild(track);
    elements.topCandidates.appendChild(li);
  });

  if (usedBaseline) {
    const uniqueUnknown = Array.from(new Set(unknownWords));
    elements.unknownWarning.textContent =
      `None of the entered words (${uniqueUnknown.join(", ")}) are in the 159-word training vocabulary. Showing the SimpleRNN model's baseline prediction; add words like "model", "neural", "python", or "data" for context-specific results.`;
    elements.unknownWarning.hidden = false;
  } else if (unknownWords.length > 0) {
    const uniqueUnknown = Array.from(new Set(unknownWords));
    elements.unknownWarning.textContent =
      `Ignored out-of-vocabulary word(s): ${uniqueUnknown.join(", ")}. Prediction used the remaining known words.`;
    elements.unknownWarning.hidden = false;
  } else {
    elements.unknownWarning.textContent = "";
    elements.unknownWarning.hidden = true;
  }

  addHistoryEntry(rawText, best.word, bestConfText);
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

  const usedBaseline = knownTokens.length === 0;

  setLoading(true);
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
    const topPredictions = candidates.slice(0, TOP_K_PREDICTIONS);

    if (topPredictions.length === 0) {
      showError("No valid vocabulary prediction could be produced.");
      return;
    }

    renderPredictionResult(rawText, topPredictions, unknownWords, usedBaseline, elapsedMs);
  } catch (err) {
    console.error("Prediction failed:", err);
    showError(`Prediction failed: ${err.message || "Unexpected TensorFlow.js error."}`);
  } finally {
    setLoading(false);
  }
}

async function handleCopyPrediction() {
  if (!lastPredictedWord) return;

  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      await navigator.clipboard.writeText(lastPredictedWord);
    } else {
      const temp = document.createElement("textarea");
      temp.value = lastPredictedWord;
      temp.setAttribute("readonly", "");
      temp.style.position = "fixed";
      temp.style.opacity = "0";
      document.body.appendChild(temp);
      temp.select();
      document.execCommand("copy");
      document.body.removeChild(temp);
    }

    if (copyFeedbackTimer) clearTimeout(copyFeedbackTimer);
    elements.copyBtn.classList.add("copied");
    elements.copyBtn.textContent = `Copied "${lastPredictedWord}"!`;
    copyFeedbackTimer = setTimeout(() => {
      resetCopyButton();
    }, 1800);
  } catch (err) {
    console.error("Copy failed:", err);
    showError("Unable to copy prediction to clipboard in this browser.");
  }
}

function handleClearAll() {
  clearError();
  elements.sentenceInput.value = "";
  updateCounters();
  lastPredictedWord = "";
  resetCopyButton();
  elements.resultContent.hidden = true;
  elements.resultPlaceholder.hidden = false;
  elements.unknownWarning.textContent = "";
  elements.unknownWarning.hidden = true;
  elements.inferenceMeta.textContent = "Browser Inference";
  clearHistoryOnly();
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
  initTheme();
  loadHistory();
  renderHistory();
  updateCounters();
  resetCopyButton();

  elements.themeToggle.addEventListener("click", toggleTheme);
  elements.sentenceInput.addEventListener("input", updateCounters);
  elements.predictBtn.addEventListener("click", handlePredict);
  elements.clearAllBtn.addEventListener("click", handleClearAll);
  elements.copyBtn.addEventListener("click", handleCopyPrediction);
  elements.clearHistoryBtn.addEventListener("click", clearHistoryOnly);

  elements.sentenceInput.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      handlePredict();
    }
  });

  document.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      elements.sentenceInput.value = btn.getAttribute("data-sample") || "";
      updateCounters();
      clearError();
      if (rnnModel && tokenizerConfig) {
        handlePredict();
      }
    });
  });

  initApp();
});
