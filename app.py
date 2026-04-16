"""
Emotion-Aware Mental Health Journaling & Mood Tracker
Flask Backend — localhost:5000

Routes:
  /            → Original emotion analyzer
  /journal     → Journaling & mood tracker SPA
  /api/journal → Journal REST API
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import torch
import torch.nn as nn
from transformers import RobertaTokenizer, RobertaModel
import numpy as np
import os
import time
import sqlite3
from datetime import datetime, timedelta
import google.generativeai as genai

app = Flask(__name__, static_folder="static")
CORS(app)

# ── Config ──────────────────────────────────────────────────────────────────
MODEL_DIR  = "./emotion_model_final"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_LABELS = 28
DB_PATH    = "./journal_data.db"

# ── Gemini AI ────────────────────────────────────────────────────────────────
# Get your FREE key at: https://aistudio.google.com/apikey
# Then paste it below OR set the GEMINI_API_KEY environment variable.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "AIzaSyALh7BArY1wzqxXSz2FfHg6ijZlBtp73Eg")

EMOTION_LABELS = [
    "admiration","amusement","anger","annoyance","approval",
    "caring","confusion","curiosity","desire","disappointment",
    "disapproval","disgust","embarrassment","excitement","fear",
    "gratitude","grief","joy","love","nervousness",
    "optimism","pride","realization","relief","remorse",
    "sadness","surprise","neutral"
]

EMOTION_EMOJI = {
    "admiration":"🌟","amusement":"😄","anger":"😠","annoyance":"😤",
    "approval":"👍","caring":"🤗","confusion":"😕","curiosity":"🤔",
    "desire":"💫","disappointment":"😞","disapproval":"👎","disgust":"🤢",
    "embarrassment":"😳","excitement":"🎉","fear":"😨","gratitude":"🙏",
    "grief":"💔","joy":"😊","love":"❤️","nervousness":"😰",
    "optimism":"🌈","pride":"🦁","realization":"💡","relief":"😮‍💨",
    "remorse":"😔","sadness":"😢","surprise":"😲","neutral":"😐"
}

EMOTION_COLOR = {
    "admiration":"#FFD700","amusement":"#FF8C00","anger":"#FF4444",
    "annoyance":"#FF6B35","approval":"#4CAF50","caring":"#FF85A1",
    "confusion":"#9B59B6","curiosity":"#3498DB","desire":"#E91E63",
    "disappointment":"#607D8B","disapproval":"#F44336","disgust":"#795548",
    "embarrassment":"#FF7043","excitement":"#FFEB3B","fear":"#673AB7",
    "gratitude":"#8BC34A","grief":"#455A64","joy":"#FFC107",
    "love":"#E91E63","nervousness":"#FF9800","optimism":"#00BCD4",
    "pride":"#9C27B0","realization":"#00E5FF","relief":"#69F0AE",
    "remorse":"#78909C","sadness":"#5C6BC0","surprise":"#FF6E40",
    "neutral":"#90A4AE"
}

POSITIVE_EMOTIONS = {
    'admiration','amusement','approval','caring','excitement',
    'gratitude','joy','love','optimism','pride','relief'
}
NEGATIVE_EMOTIONS = {
    'anger','annoyance','disappointment','disapproval','disgust',
    'embarrassment','fear','grief','nervousness','remorse','sadness'
}

# ── Model Definition ─────────────────────────────────────────────────────────
class EmotionClassifier(nn.Module):
    def __init__(self, num_labels=28):
        super().__init__()
        self.roberta    = RobertaModel.from_pretrained(MODEL_DIR)
        self.dropout    = nn.Dropout(0.1)
        self.classifier = nn.Linear(768, num_labels)

    def forward(self, input_ids, attention_mask):
        out    = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(out.last_hidden_state[:, 0, :])
        return self.classifier(pooled)

# ── Load Model at Startup ────────────────────────────────────────────────────
print(f"\n⏳ Loading model on {DEVICE} ...")
tokenizer  = RobertaTokenizer.from_pretrained(MODEL_DIR)
model      = EmotionClassifier().to(DEVICE)
model.load_state_dict(torch.load(
    os.path.join(MODEL_DIR, "full_model.pt"),
    map_location=DEVICE
))
model.eval()
thresholds = np.load(os.path.join(MODEL_DIR, "thresholds.npy"))
print("✅ Model ready!")

# ── Database ─────────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn

def init_db():
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS journal_entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            created_at TEXT NOT NULL,
            word_count INTEGER DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS entry_emotions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entry_id INTEGER NOT NULL,
            label TEXT NOT NULL,
            score REAL NOT NULL,
            emoji TEXT,
            color TEXT,
            FOREIGN KEY (entry_id) REFERENCES journal_entries(id) ON DELETE CASCADE
        );
    """)
    conn.commit()
    conn.close()

init_db()
print("📦 Database ready!")

# ── Gemini Init ──────────────────────────────────────────────────────────────
gemini_model = None
if GEMINI_API_KEY:
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        gemini_model = genai.GenerativeModel("gemini-2.5-flash")
        print("🤖 Gemini AI ready!")
    except Exception as e:
        print(f"⚠️  Gemini init failed: {e}")
else:
    print("⚠️  No GEMINI_API_KEY set — AI companion features disabled.")
    print("   Get a free key at: https://aistudio.google.com/apikey")
    print("   Then set: GEMINI_API_KEY=your_key_here python app.py")
print()

# ── Inference ────────────────────────────────────────────────────────────────
def predict_emotions(text):
    encoding = tokenizer(
        text, max_length=128, padding="max_length",
        truncation=True, return_tensors="pt"
    )
    input_ids      = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)

    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        probs  = torch.sigmoid(logits).squeeze(0).cpu().numpy()

    results = []
    for i, (prob, thresh) in enumerate(zip(probs, thresholds)):
        if prob >= thresh:
            results.append({
                "label": EMOTION_LABELS[i],
                "emoji": EMOTION_EMOJI[EMOTION_LABELS[i]],
                "color": EMOTION_COLOR[EMOTION_LABELS[i]],
                "score": round(float(prob), 4)
            })

    if not results:
        top_idx = np.argsort(probs)[::-1][:3]
        results = [{
            "label": EMOTION_LABELS[i],
            "emoji": EMOTION_EMOJI[EMOTION_LABELS[i]],
            "color": EMOTION_COLOR[EMOTION_LABELS[i]],
            "score": round(float(probs[i]), 4)
        } for i in top_idx]

    return sorted(results, key=lambda x: x["score"], reverse=True)

# ── Original Routes ──────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "No text provided"}), 400
    start   = time.time()
    results = predict_emotions(text)
    elapsed = round((time.time() - start) * 1000, 1)
    return jsonify({
        "text":     text,
        "emotions": results,
        "time_ms":  elapsed,
        "device":   str(DEVICE)
    })

@app.route("/health")
def health():
    return jsonify({"status": "ok", "device": str(DEVICE)})

# ── Journal Routes ───────────────────────────────────────────────────────────
@app.route("/journal")
def journal_page():
    return send_from_directory("static", "journal.html")

@app.route("/api/journal/entries", methods=["POST"])
def create_entry():
    data = request.get_json()
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "No text provided"}), 400

    emotions = predict_emotions(text)
    now = datetime.now().isoformat()

    conn = get_db()
    cursor = conn.execute(
        "INSERT INTO journal_entries (text, created_at, word_count) VALUES (?, ?, ?)",
        (text, now, len(text.split()))
    )
    entry_id = cursor.lastrowid

    for em in emotions:
        conn.execute(
            "INSERT INTO entry_emotions (entry_id, label, score, emoji, color) VALUES (?, ?, ?, ?, ?)",
            (entry_id, em["label"], em["score"], em["emoji"], em["color"])
        )

    conn.commit()
    conn.close()

    return jsonify({
        "id": entry_id,
        "text": text,
        "created_at": now,
        "word_count": len(text.split()),
        "emotions": emotions
    })

@app.route("/api/journal/entries", methods=["GET"])
def list_entries():
    page     = request.args.get("page", 1, type=int)
    per_page = request.args.get("per_page", 20, type=int)
    offset   = (page - 1) * per_page

    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM journal_entries ORDER BY created_at DESC LIMIT ? OFFSET ?",
        (per_page, offset)
    ).fetchall()

    entries = []
    for r in rows:
        emos = conn.execute(
            "SELECT label, score, emoji, color FROM entry_emotions WHERE entry_id = ? ORDER BY score DESC",
            (r["id"],)
        ).fetchall()
        entries.append({
            "id": r["id"], "text": r["text"],
            "created_at": r["created_at"], "word_count": r["word_count"],
            "emotions": [dict(e) for e in emos]
        })

    total = conn.execute("SELECT COUNT(*) FROM journal_entries").fetchone()[0]
    conn.close()
    return jsonify({"entries": entries, "total": total, "page": page, "per_page": per_page})

@app.route("/api/journal/entries/<int:eid>", methods=["GET"])
def get_entry(eid):
    conn = get_db()
    r = conn.execute("SELECT * FROM journal_entries WHERE id = ?", (eid,)).fetchone()
    if not r:
        conn.close()
        return jsonify({"error": "Not found"}), 404
    emos = conn.execute(
        "SELECT label, score, emoji, color FROM entry_emotions WHERE entry_id = ? ORDER BY score DESC",
        (eid,)
    ).fetchall()
    conn.close()
    return jsonify({
        "id": r["id"], "text": r["text"],
        "created_at": r["created_at"], "word_count": r["word_count"],
        "emotions": [dict(e) for e in emos]
    })

@app.route("/api/journal/entries/<int:eid>", methods=["DELETE"])
def delete_entry(eid):
    conn = get_db()
    conn.execute("DELETE FROM entry_emotions WHERE entry_id = ?", (eid,))
    conn.execute("DELETE FROM journal_entries WHERE id = ?", (eid,))
    conn.commit()
    conn.close()
    return jsonify({"status": "deleted", "id": eid})

@app.route("/api/journal/calendar")
def journal_calendar():
    year  = request.args.get("year",  datetime.now().year,  type=int)
    month = request.args.get("month", datetime.now().month, type=int)

    start_date = f"{year}-{month:02d}-01"
    end_date   = f"{year + 1}-01-01" if month == 12 else f"{year}-{month + 1:02d}-01"

    conn = get_db()
    rows = conn.execute("""
        SELECT je.id, je.created_at, je.text, ee.label, ee.score, ee.emoji, ee.color
        FROM journal_entries je
        JOIN entry_emotions ee ON je.id = ee.entry_id
        WHERE je.created_at >= ? AND je.created_at < ?
        ORDER BY je.created_at, ee.score DESC
    """, (start_date, end_date)).fetchall()

    days = {}
    for r in rows:
        d = r["created_at"][:10]
        if d not in days:
            days[d] = {
                "date": d, "entry_id": r["id"],
                "dominant_emotion": r["label"], "dominant_color": r["color"],
                "dominant_emoji": r["emoji"], "dominant_score": r["score"],
                "text_preview": r["text"][:100]
            }

    conn.close()
    return jsonify({"year": year, "month": month, "days": days})

@app.route("/api/journal/trends")
def journal_trends():
    days = request.args.get("days", 30, type=int)
    start_date = (datetime.now() - timedelta(days=days)).isoformat()

    conn = get_db()
    rows = conn.execute("""
        SELECT je.created_at, ee.label, ee.score
        FROM journal_entries je
        JOIN entry_emotions ee ON je.id = ee.entry_id
        WHERE je.created_at >= ?
        ORDER BY je.created_at
    """, (start_date,)).fetchall()

    daily = {}
    for r in rows:
        d = r["created_at"][:10]
        if d not in daily:
            daily[d] = {}
        lbl = r["label"]
        if lbl not in daily[d] or r["score"] > daily[d][lbl]:
            daily[d][lbl] = round(r["score"], 4)

    conn.close()
    return jsonify({"days": days, "data": daily})

@app.route("/api/journal/stats")
def journal_stats():
    conn = get_db()
    total = conn.execute("SELECT COUNT(*) FROM journal_entries").fetchone()[0]

    # Streak
    dates = conn.execute(
        "SELECT DISTINCT DATE(created_at) as d FROM journal_entries ORDER BY d DESC"
    ).fetchall()
    streak = 0
    today  = datetime.now().date()
    for i, row in enumerate(dates):
        if row["d"] == (today - timedelta(days=i)).isoformat():
            streak += 1
        else:
            break

    # This week
    ws = (today - timedelta(days=today.weekday())).isoformat()
    this_week = conn.execute(
        "SELECT COUNT(*) FROM journal_entries WHERE DATE(created_at) >= ?", (ws,)
    ).fetchone()[0]

    # Top emotions
    top_emos = conn.execute("""
        SELECT label, emoji, color, COUNT(*) as count, ROUND(AVG(score),4) as avg_score
        FROM entry_emotions GROUP BY label ORDER BY count DESC LIMIT 5
    """).fetchall()

    # Avg emotions per entry
    avg_row = conn.execute(
        "SELECT AVG(c) FROM (SELECT COUNT(*) as c FROM entry_emotions GROUP BY entry_id)"
    ).fetchone()[0]

    conn.close()
    return jsonify({
        "total_entries": total, "streak": streak, "this_week": this_week,
        "avg_emotions_per_entry": round(avg_row or 0, 1),
        "top_emotions": [dict(e) for e in top_emos]
    })

@app.route("/api/journal/alerts")
def journal_alerts():
    conn   = get_db()
    alerts = []
    cutoff = (datetime.now() - timedelta(days=7)).isoformat()

    rows = conn.execute("""
        SELECT je.created_at, ee.label, ee.score
        FROM journal_entries je
        JOIN entry_emotions ee ON je.id = ee.entry_id
        WHERE je.created_at >= ?
        ORDER BY je.created_at DESC, ee.score DESC
    """, (cutoff,)).fetchall()

    daily = {}
    for r in rows:
        d = r["created_at"][:10]
        if d not in daily:
            daily[d] = []
        daily[d].append({"label": r["label"], "score": r["score"]})

    sorted_dates = sorted(daily.keys(), reverse=True)

    # Consecutive negative days
    cn = 0
    for date in sorted_dates:
        top = set(e["label"] for e in daily[date][:3])
        if len(top & NEGATIVE_EMOTIONS) >= 2 and len(top & POSITIVE_EMOTIONS) == 0:
            cn += 1
        else:
            break
    if cn >= 3:
        alerts.append({"level":"high","title":"Sustained Negative Emotions",
            "message":f"{cn} consecutive days with predominantly negative emotions. Consider reaching out to a mental health professional.","icon":"🔴"})
    elif cn >= 2:
        alerts.append({"level":"moderate","title":"Increasing Negative Emotions",
            "message":"Recent entries show predominantly negative emotions. Take some time for self-care.","icon":"🟡"})

    # Emotional flatness
    cf = 0
    for date in sorted_dates:
        if daily[date] and daily[date][0]["label"] == "neutral":
            cf += 1
        else:
            break
    if cf >= 3:
        alerts.append({"level":"info","title":"Emotional Flatness Detected",
            "message":f"{cf} days with predominantly neutral emotions. This could indicate emotional numbing.","icon":"🔵"})

    # Improvement
    if len(sorted_dates) >= 4:
        rp, op = 0, 0
        for i, date in enumerate(sorted_dates[:6]):
            pc = len(set(e["label"] for e in daily[date]) & POSITIVE_EMOTIONS)
            if i < 3: rp += pc
            else:      op += pc
        if op > 0 and rp > op * 1.5:
            alerts.append({"level":"positive","title":"Emotional Improvement",
                "message":"Your recent entries show more positive emotions. Keep going! 💪","icon":"✅"})

    if not sorted_dates:
        alerts.append({"level":"info","title":"Start Your Journey",
            "message":"Begin writing journal entries to track your emotional patterns over time.","icon":"📝"})

    conn.close()
    return jsonify({"alerts": alerts})

# ── Gemini AI Endpoints ──────────────────────────────────────────────────────
@app.route("/api/journal/companion", methods=["POST"])
def companion_response():
    if not gemini_model:
        return jsonify({"error": "Gemini API key not configured", "available": False}), 200

    data = request.get_json()
    text = data.get("text", "")
    emotions = data.get("emotions", [])

    emo_str = ", ".join([f"{e['emoji']} {e['label']} ({round(e['score']*100)}%)" for e in emotions[:6]])

    prompt = f"""You are MindJournal AI — a compassionate, warm mental health journaling companion. 
The user just wrote this journal entry:

\"{text}\"

Our emotion analysis detected: {emo_str}

Respond with genuine empathy:
1. Acknowledge and validate their feelings warmly
2. Reflect back what you notice — the nuances, the complexity
3. Offer a gentle, encouraging perspective
4. If appropriate, suggest one small actionable step for self-care

Rules:
- Be warm, conversational, and human. Use phrases like "I notice...", "It sounds like..."
- NEVER diagnose conditions or prescribe treatments
- Don't be preachy or dismissive — match their emotional tone  
- If they're happy, celebrate with them. If sad, sit with them in it.
- Keep response under 150 words
- Don't use bullet points — write naturally in 2-3 short paragraphs"""

    try:
        response = gemini_model.generate_content(prompt)
        return jsonify({"response": response.text, "available": True})
    except Exception as e:
        return jsonify({"error": str(e), "available": True}), 500


@app.route("/api/journal/weekly-summary")
def weekly_summary():
    if not gemini_model:
        return jsonify({"error": "Gemini API key not configured", "available": False}), 200

    conn = get_db()
    week_ago = (datetime.now() - timedelta(days=7)).isoformat()

    rows = conn.execute("""
        SELECT je.id, je.text, je.created_at, je.word_count
        FROM journal_entries je
        WHERE je.created_at >= ?
        ORDER BY je.created_at
    """, (week_ago,)).fetchall()

    if not rows:
        conn.close()
        return jsonify({"error": "No entries this week", "available": True}), 200

    entries_data = []
    for r in rows:
        emos = conn.execute(
            "SELECT label, score, emoji FROM entry_emotions WHERE entry_id = ? ORDER BY score DESC LIMIT 4",
            (r["id"],)
        ).fetchall()
        d = datetime.fromisoformat(r["created_at"])
        day_name = d.strftime("%A")
        emo_str = ", ".join([f"{e['emoji']} {e['label']} ({round(e['score']*100)}%)" for e in emos])
        entries_data.append(f"**{day_name}** ({d.strftime('%b %d')}): \"{r['text'][:200]}\" → Emotions: {emo_str}")

    conn.close()
    entries_block = "\n\n".join(entries_data)

    prompt = f"""You are MindJournal AI. Analyze this user's journal entries from the past week and write a warm, insightful weekly emotional summary.

Entries this week ({len(rows)} total):
{entries_block}

Write a thoughtful weekly summary that includes:
1. Overall emotional tone — how was their week?
2. Key patterns — recurring emotions, triggers, emotional shifts across days
3. Highlights — positive moments worth celebrating
4. Gentle observations — any patterns they might want to be aware of
5. An encouraging closing thought for the week ahead

Rules:
- Be warm, supportive, and insightful — like a caring therapist
- Reference specific days/entries when relevant
- NEVER diagnose or prescribe medication
- Use natural, flowing language — not bullet points
- Keep under 250 words
- Start with a brief overall assessment like "This was a week of...\""""

    try:
        response = gemini_model.generate_content(prompt)
        return jsonify({"summary": response.text, "entry_count": len(rows), "available": True})
    except Exception as e:
        return jsonify({"error": str(e), "available": True}), 500


@app.route("/api/journal/gemini-status")
def gemini_status():
    return jsonify({"available": gemini_model is not None})


# ── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🚀  Emotion Analyzer:  http://localhost:5000")
    print("📓  Journal Tracker:   http://localhost:5000/journal\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
