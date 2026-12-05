# 🎙️ Urdu Podcast Emotion Analyzer

[![Open the app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://urdu-podcast-emotion-analyser.streamlit.app)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-ee4c2c)
![Model](https://img.shields.io/badge/encoder-multilingual--e5--base-yellow)

Upload a transcribed **Urdu podcast episode** and see, clip by clip, which emotion is being expressed, and how
the emotional tone of the episode changes **every five minutes**.

Built for the Deep Learning course project *"Emotion, Genre, and Time Trends in Podcasts"* (BS Computer Science),
by **Muhammad Haris** (23P-3064) and **Ali Murtaza** (23P-0634).

![Emotion trend per 5-minute window](docs/app_trend.png)

## What the app does
1. **Upload** a CSV with one row per clip: `start_s` (seconds from the start) and `transcript` (Urdu text).
   `segment_id` and `speaker` are optional.
2. **Validates** the file: missing columns, empty files, non-CSV files and bad rows are reported clearly.
3. **Embeds** every clip with `intfloat/multilingual-e5-base` and **classifies** it into one of 12 emotions
   (neutral, anger, happy, sad, fear, surprise, disgust, contempt, sarcastic, excited, sympathetic, hopeful).
4. **Shows**:
   - a per-clip prediction table with confidence, downloadable as CSV
   - the share of each emotion in every 5-minute window (stacked chart)
   - a per-clip emotion timeline
   - summary statistics

A 150-clip (one-hour) episode is processed in about 25 seconds on a laptop CPU, with a live progress bar. The
model is loaded once and shared across sessions.

## How it works
| Step | Choice | Why |
|---|---|---|
| Text encoder | multilingual-e5-base, mean pooling | Best of the three encoders we compared (Word2Vec, XLM-R, e5) |
| Classifier | 2-layer MLP (LayerNorm, GELU, dropout), square-root inverse class weights | Handles the 61 % neutral imbalance without over-predicting rare emotions |
| Training labels | Human emotion annotations (12 classes) | Human-trained models beat models trained on the LLM's labels when judged by people |
| Evaluation | Episode-level train/validation/test split, 3 seeds | No episode appears in two splits, so there is no speaker or topic leakage |

**Test results** (45 held-out episodes, human labels): macro-F1 **0.175**, UAR **0.191** over 12 emotions.
On the 7-class scale used by the Qwen LLM labels, the same kind of model reaches **0.256** macro-F1, compared
with 0.235 for the same model trained on Qwen's labels. The model also reproduces the human 5-minute emotion
trend almost exactly (mean bias −0.01 in the non-neutral share).

To fit free CPU hosting, the encoder's word-embedding table is stored in float16; on a 150-clip test episode
this gives identical predictions to the float32 model.

## Run it locally
```bash
pip install -r requirements.txt   # Linux, Python 3.12 (the torch line is the CPU wheel)
streamlit run app.py
```
On Windows or macOS, install `torch` from https://pytorch.org first and remove the torch line.

## Repository contents
```
app.py            Streamlit interface
inference.py      input validation, encoder loading, batched prediction
models.py         the classifier architectures
model/            trained classifier weights (1.6 MB) and settings
docs/             screenshot
```
This repository contains **only code and trained weights**. It contains no course data: no transcripts,
labels or audio.
