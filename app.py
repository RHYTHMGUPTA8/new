"""
app.py
------
Main Flask application for the Customer Feedback & Sentiment Analysis System.
Handles routes for:
 - Index page (review input + CSV upload)
 - Dashboard page (analytics visualization)
 - /predict  : Real-time sentiment prediction (JSON API)
 - /upload   : Bulk CSV upload & analysis
 - /api/analytics : Aggregated analytics data for charts
 - /export   : Download analyzed reviews as CSV
"""

import os
import re
import io
import string
import json
import joblib
import pandas as pd
import numpy as np
import nltk

from flask import (Flask, render_template, request, jsonify,
                   session, redirect, url_for, Response)
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from collections import Counter
from datetime import datetime

# ─── NLTK Bootstrap ──────────────────────────────────────────────────────────
for pkg in ['stopwords', 'wordnet', 'punkt', 'omw-1.4']:
    nltk.download(pkg, quiet=True)

# ─── Flask App Config ─────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = 'feedback_system_secret_2024'   # Required for session storage
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 MB max upload

# ─── Load ML Model ────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')

try:
    ml_model   = joblib.load(os.path.join(MODEL_DIR, 'sentiment_model.pkl'))
    vectorizer = joblib.load(os.path.join(MODEL_DIR, 'vectorizer.pkl'))
    ML_READY   = True
    print("✅ ML model loaded successfully.")
except Exception as e:
    ML_READY   = False
    ml_model   = None
    vectorizer = None
    print(f"⚠️  ML model not found. Run model/train_model.py first. ({e})")

# ─── VADER Analyzer ───────────────────────────────────────────────────────────
vader = SentimentIntensityAnalyzer()

# ─── Preprocessing ────────────────────────────────────────────────────────────
lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words('english'))
NEGATION_WORDS = {'not', 'no', 'never', 'nor', 'neither', 'nobody',
                   'nowhere', 'nothing', 'hardly', 'barely', 'scarcely'}
stop_words -= NEGATION_WORDS

EMOJI_MAP = {
    '😊': 'happy', '😄': 'happy',  '😍': 'love',  '❤️': 'love',
    '👍': 'good',  '🎉': 'great',  '😢': 'sad',   '😡': 'angry',
    '😠': 'angry', '👎': 'bad',    '💯': 'perfect','🔥': 'amazing',
    '😞': 'disappointed', '🤩': 'awesome',
}

def replace_emojis(text: str) -> str:
    for emoji, word in EMOJI_MAP.items():
        text = text.replace(emoji, f' {word} ')
    return text

def preprocess(text: str) -> str:
    """Clean and normalize review text for ML prediction."""
    if not isinstance(text, str):
        return ""
    text = replace_emojis(text)
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r"[^\w\s']", ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    tokens = text.split()
    processed = []
    negate = False
    for token in tokens:
        if token in NEGATION_WORDS:
            negate = True
            processed.append(token)
        elif negate and token not in string.punctuation:
            processed.append(token + '_neg')
            negate = False
        else:
            if token not in stop_words and len(token) > 1:
                processed.append(lemmatizer.lemmatize(token))
    return ' '.join(processed)

# ─── Category Classification ──────────────────────────────────────────────────
CATEGORY_KEYWORDS = {
    'Product Quality': [
        'quality', 'product', 'material', 'build', 'durable', 'defective',
        'broke', 'broken', 'excellent quality', 'poor quality', 'cheap',
        'premium', 'flimsy', 'sturdy', 'color', 'size', 'packaging'
    ],
    'Delivery': [
        'delivery', 'shipping', 'shipped', 'courier', 'arrived', 'package',
        'dispatched', 'tracking', 'late', 'fast delivery', 'delayed', 'transit',
        'days', 'expected date', 'on time', 'express'
    ],
    'Customer Service': [
        'customer service', 'support', 'agent', 'representative', 'team',
        'helped', 'resolved', 'rude', 'polite', 'responsive', 'ignored',
        'complaint', 'ticket', 'chat', 'call', 'hold'
    ],
    'App Experience': [
        'app', 'application', 'software', 'interface', 'ui', 'ux', 'crash',
        'bug', 'glitch', 'feature', 'login', 'update', 'notification',
        'slow', 'fast', 'smooth', 'design', 'dark mode'
    ],
    'Pricing': [
        'price', 'cost', 'expensive', 'cheap', 'worth', 'value', 'money',
        'refund', 'charge', 'fee', 'discount', 'overpriced', 'affordable',
        'budget', 'payment'
    ],
}

def classify_category(text: str) -> str:
    """Keyword-based category classification."""
    text_lower = text.lower()
    scores = {}
    for category, keywords in CATEGORY_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        scores[category] = score
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else 'Other'

# ─── Sentiment Prediction ─────────────────────────────────────────────────────
def predict_sentiment(text: str) -> dict:
    """
    Dual-model sentiment prediction:
    - VADER for rule-based score
    - ML model (TF-IDF + LR) if available
    - Final label = ensemble majority vote
    Returns: sentiment, confidence, vader_scores, category
    """
    # VADER prediction
    vader_scores = vader.polarity_scores(text)
    compound = vader_scores['compound']
    if compound >= 0.05:
        vader_label = 'positive'
    elif compound <= -0.05:
        vader_label = 'negative'
    else:
        vader_label = 'neutral'

    # ML prediction (if model is loaded)
    ml_label      = None
    ml_confidence = None
    if ML_READY:
        clean = preprocess(text)
        vec   = vectorizer.transform([clean])
        ml_label = ml_model.predict(vec)[0]
        proba    = ml_model.predict_proba(vec)[0]
        ml_confidence = float(round(max(proba) * 100, 1))

    # Ensemble: If both models agree → high confidence; else use ML label
    if ML_READY:
        final_label = ml_label if ml_label else vader_label
        if ml_label == vader_label:
            confidence = min(98.0, (ml_confidence or 0) + 5)
        else:
            confidence = ml_confidence or 70.0
    else:
        final_label = vader_label
        confidence  = round(abs(compound) * 100, 1) if compound != 0 else 50.0

    category = classify_category(text)

    return {
        'sentiment':   final_label,
        'confidence':  confidence,
        'vader_scores': vader_scores,
        'ml_label':    ml_label,
        'category':    category,
    }

# ─── Session Store Helpers ────────────────────────────────────────────────────
def get_reviews() -> list:
    """Retrieve reviews list from session (or empty list)."""
    return session.get('reviews', [])

def save_reviews(reviews: list):
    """Persist reviews list into session."""
    session['reviews'] = reviews

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    """Render the main review input page."""
    review_count = len(get_reviews())
    return render_template('index.html', review_count=review_count)


@app.route('/dashboard')
def dashboard():
    """Render the analytics dashboard."""
    reviews = get_reviews()
    return render_template('dashboard.html', review_count=len(reviews))


@app.route('/predict', methods=['POST'])
def predict():
    """
    API: Predict sentiment of a single review.
    Expects JSON body: { "review": "text..." }
    Returns: sentiment, confidence, category, vader_scores
    """
    data = request.get_json(force=True)
    review_text = data.get('review', '').strip()

    if not review_text:
        return jsonify({'error': 'Review text is required.'}), 400

    result = predict_sentiment(review_text)

    # Store in session for dashboard aggregation
    reviews = get_reviews()
    reviews.append({
        'id':         len(reviews) + 1,
        'review_text': review_text,
        'sentiment':  result['sentiment'],
        'confidence': result['confidence'],
        'category':   result['category'],
        'timestamp':  datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    })
    save_reviews(reviews)

    return jsonify(result)


@app.route('/upload', methods=['POST'])
def upload():
    """
    Upload a CSV file of reviews for bulk analysis.
    CSV must have a column named 'review_text'.
    Returns: JSON with analyzed results.
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded.'}), 400

    file = request.files['file']
    if not file.filename.endswith('.csv'):
        return jsonify({'error': 'Only CSV files are supported.'}), 400

    try:
        df = pd.read_csv(io.StringIO(file.read().decode('utf-8')))
    except Exception as e:
        return jsonify({'error': f'Failed to read CSV: {str(e)}'}), 400

    # Support both 'review_text' and 'review' column names
    col = None
    for c in ['review_text', 'review', 'text', 'comment', 'feedback']:
        if c in df.columns:
            col = c
            break

    if col is None:
        return jsonify({'error': 'CSV must contain a column: review_text, review, text, comment, or feedback'}), 400

    reviews = get_reviews()
    analyzed = []

    for _, row in df.iterrows():
        text = str(row[col]).strip()
        if not text or text == 'nan':
            continue

        result = predict_sentiment(text)
        entry = {
            'id':          len(reviews) + 1,
            'review_text': text,
            'sentiment':   result['sentiment'],
            'confidence':  result['confidence'],
            'category':    result['category'],
            'timestamp':   row.get('timestamp', datetime.now().strftime('%Y-%m-%d')),
        }
        reviews.append(entry)
        analyzed.append(entry)

    save_reviews(reviews)

    return jsonify({
        'message':     f'Successfully analyzed {len(analyzed)} reviews.',
        'total_reviews': len(reviews),
        'analyzed':    analyzed,
    })


@app.route('/api/analytics')
def analytics():
    """
    API: Return aggregated analytics data for the dashboard charts.
    Returns complete stats: sentiment counts, categories, top keywords,
    trend data, and word cloud frequencies.
    """
    reviews = get_reviews()

    if not reviews:
        # Return demo data if no reviews analyzed yet
        return jsonify(_demo_analytics())

    df = pd.DataFrame(reviews)

    # ── Sentiment Distribution ────────────────────────────────────────────────
    total = len(df)
    sentiment_counts = df['sentiment'].value_counts().to_dict()
    pos_count  = sentiment_counts.get('positive', 0)
    neg_count  = sentiment_counts.get('negative', 0)
    neu_count  = sentiment_counts.get('neutral',  0)

    pos_pct = round(pos_count / total * 100, 1)
    neg_pct = round(neg_count / total * 100, 1)
    neu_pct = round(neu_count / total * 100, 1)

    # ── Category Distribution ─────────────────────────────────────────────────
    category_counts = df['category'].value_counts().to_dict()

    # ── Sentiment Trend (last 30 reviews as time series) ─────────────────────
    trend_data = _build_trend(df)

    # ── Top Keywords ──────────────────────────────────────────────────────────
    positive_keywords = _extract_keywords(df, 'positive', top_n=10)
    negative_keywords = _extract_keywords(df, 'negative', top_n=10)
    all_keywords      = _extract_keywords(df, None,       top_n=30)

    # ── Average Confidence ────────────────────────────────────────────────────
    avg_confidence = round(df['confidence'].mean(), 1)

    return jsonify({
        'total':           total,
        'positive_count':  pos_count,
        'negative_count':  neg_count,
        'neutral_count':   neu_count,
        'positive_pct':    pos_pct,
        'negative_pct':    neg_pct,
        'neutral_pct':     neu_pct,
        'avg_confidence':  avg_confidence,
        'sentiment_distribution': {
            'labels': ['Positive', 'Negative', 'Neutral'],
            'data':   [pos_count, neg_count, neu_count],
        },
        'category_distribution': {
            'labels': list(category_counts.keys()),
            'data':   list(category_counts.values()),
        },
        'trend':              trend_data,
        'positive_keywords':  positive_keywords,
        'negative_keywords':  negative_keywords,
        'word_cloud':         all_keywords,
        'recent_reviews':     reviews[-10:][::-1],  # Last 10, newest first
    })


def _build_trend(df: pd.DataFrame) -> dict:
    """Compute sentiment trend over last 30 reviews."""
    recent = df.tail(30).reset_index(drop=True)
    labels  = [str(i + 1) for i in range(len(recent))]
    pos_vals, neg_vals, neu_vals = [], [], []

    # Rolling 5-review window
    window = 5
    for i in range(len(recent)):
        window_df = recent.iloc[max(0, i - window + 1): i + 1]
        counts = window_df['sentiment'].value_counts()
        total  = len(window_df)
        pos_vals.append(round(counts.get('positive', 0) / total * 100, 1))
        neg_vals.append(round(counts.get('negative', 0) / total * 100, 1))
        neu_vals.append(round(counts.get('neutral',  0) / total * 100, 1))

    return {'labels': labels, 'positive': pos_vals,
            'negative': neg_vals, 'neutral': neu_vals}


def _extract_keywords(df: pd.DataFrame, sentiment: str | None, top_n: int = 10) -> list:
    """Extract most frequent meaningful words from a sentiment subset."""
    COMMON_STOP = {
        'the', 'a', 'an', 'is', 'it', 'was', 'were', 'be', 'been', 'being',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
        'should', 'may', 'might', 'shall', 'this', 'that', 'these', 'those',
        'i', 'my', 'me', 'we', 'our', 'you', 'your', 'he', 'she', 'they',
        'and', 'or', 'but', 'of', 'in', 'on', 'at', 'to', 'for', 'with',
        'by', 'from', 'as', 'so', 'very', 'too', 'also', 'just', 'get',
        'got', 'im', 'ive', 'its', 'am', 'are', 'not_neg', 'really',
    }

    subset = df if sentiment is None else df[df['sentiment'] == sentiment]
    if subset.empty:
        return []

    all_words = []
    for text in subset['review_text']:
        words = re.findall(r'\b[a-zA-Z]{3,}\b', str(text).lower())
        all_words.extend([w for w in words if w not in COMMON_STOP])

    counter = Counter(all_words)
    return [{'word': w, 'count': c} for w, c in counter.most_common(top_n)]


def _demo_analytics() -> dict:
    """Return demonstration analytics when no reviews have been submitted."""
    return {
        'total': 0, 'positive_count': 0, 'negative_count': 0, 'neutral_count': 0,
        'positive_pct': 0, 'negative_pct': 0, 'neutral_pct': 0,
        'avg_confidence': 0,
        'sentiment_distribution': {'labels': ['Positive','Negative','Neutral'], 'data':[0,0,0]},
        'category_distribution':  {'labels': [], 'data': []},
        'trend': {'labels': [], 'positive': [], 'negative': [], 'neutral': []},
        'positive_keywords': [], 'negative_keywords': [],
        'word_cloud': [], 'recent_reviews': [],
    }


@app.route('/export')
def export_csv():
    """Download all analyzed reviews as a CSV file."""
    reviews = get_reviews()
    if not reviews:
        return redirect(url_for('dashboard'))

    df = pd.DataFrame(reviews)
    output = io.StringIO()
    df.to_csv(output, index=False)
    output.seek(0)

    return Response(
        output.getvalue(),
        mimetype='text/csv',
        headers={
            'Content-Disposition': 'attachment; filename=analyzed_reviews.csv'
        }
    )


@app.route('/clear')
def clear():
    """Clear all stored reviews from the session."""
    session.pop('reviews', None)
    return redirect(url_for('index'))


# ─── Run ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("🚀 Starting Customer Feedback & Sentiment Analysis System...")
    print("   → Index:     http://127.0.0.1:5000/")
    print("   → Dashboard: http://127.0.0.1:5000/dashboard")
    app.run(debug=True, host='0.0.0.0', port=5000)
