# 🧠 Emotion-Aware Mental Health Journaling & Mood Tracker

A full-stack web application that uses a **RoBERTa-based emotion classification model** and **Google Gemini AI** to provide personalized mental health journaling insights.

## ✨ Features

- 📝 **Emotion-Aware Journaling** — Analyze journal entries in real-time using a fine-tuned RoBERTa model
- 🎭 **Multi-Label Emotion Classification** — Detect nuanced emotions (joy, sadness, anger, fear, surprise, etc.)
- 🤖 **AI-Powered Insights** — Google Gemini generates personalized reflections and coping suggestions
- 📊 **Mood Tracking Dashboard** — Visualize emotional trends over time
- 📅 **Weekly Summaries** — Gemini-generated weekly emotional health reports

## 🛠 Tech Stack

- **Backend**: Flask (Python)
- **ML Model**: RoBERTa (fine-tuned for multi-label emotion classification)
- **Generative AI**: Google Gemini API
- **Database**: SQLite
- **Frontend**: HTML/CSS/JavaScript (served via Flask)

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- A Google Gemini API key

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd Emotion_app2

# Install dependencies
pip install -r requirements.txt
```

### Model Setup

The emotion classification model (`emotion_model_final/`) is **not included** in this repository due to size constraints (~1GB). You need to provide or train your own RoBERTa-based model and place it in the `emotion_model_final/` directory with the following structure:

```
emotion_model_final/
├── config.json
├── model.safetensors
├── tokenizer.json
├── tokenizer_config.json
├── vocab.json
├── merges.txt
└── thresholds.npy
```

### Configuration

Set your Gemini API key as an environment variable:

```bash
export GEMINI_API_KEY="your-api-key-here"
```

### Running the App

```bash
python app.py
```

The application will be available at `http://localhost:5000`.

## 📁 Project Structure

```
Emotion_app2/
├── app.py              # Main Flask application
├── requirements.txt    # Python dependencies
├── fix_tokenizer.py    # Tokenizer utility script
├── static/             # Frontend assets (CSS, JS, images)
└── emotion_model_final/  # ML model files (not tracked in git)
```

## 📦 Requirements

See `requirements.txt` for the full list of dependencies.
