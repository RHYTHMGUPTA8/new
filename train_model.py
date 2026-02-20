"""
train_model.py
--------------
Trains a Sentiment Analysis ML model using TF-IDF + Logistic Regression.
Saves the trained model and vectorizer as .pkl files for use in app.py.
"""

import os
import re
import string
import joblib
import pandas as pd
import numpy as np
import nltk

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ─── Download NLTK resources ────────────────────────────────────────────────
nltk.download('stopwords', quiet=True)
nltk.download('wordnet',   quiet=True)
nltk.download('punkt',     quiet=True)
nltk.download('omw-1.4',   quiet=True)

# ─── Text Preprocessing ──────────────────────────────────────────────────────
lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words('english'))

# Keep negation words — they are vital for sentiment
NEGATION_WORDS = {'not', 'no', 'never', 'nor', 'neither', 'nobody',
                   'nowhere', 'nothing', 'hardly', 'barely', 'scarcely'}
stop_words -= NEGATION_WORDS

# Emoji → text mapping (common ones in reviews)
EMOJI_MAP = {
    '😊': 'happy',  '😄': 'happy',  '😍': 'love',   '❤️': 'love',
    '👍': 'good',   '🎉': 'great',  '😢': 'sad',    '😡': 'angry',
    '😠': 'angry',  '👎': 'bad',    '💯': 'perfect', '🔥': 'amazing',
    '😞': 'disappointed', '🤩': 'awesome',
}

def replace_emojis(text: str) -> str:
    """Replace known emojis with descriptive words."""
    for emoji, word in EMOJI_MAP.items():
        text = text.replace(emoji, f' {word} ')
    return text

def preprocess(text: str) -> str:
    """
    Full NLP preprocessing pipeline:
    1. Replace emojis
    2. Lowercase
    3. Remove URLs & special characters
    4. Tokenize
    5. Remove stopwords (preserving negations)
    6. Lemmatize
    """
    if not isinstance(text, str):
        return ""

    text = replace_emojis(text)
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', ' ', text)
    # Remove punctuation except apostrophes (for contractions)
    text = re.sub(r"[^\w\s']", ' ', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    tokens = text.split()

    # Handle negation: append _neg to words following a negation word
    processed_tokens = []
    negate = False
    for token in tokens:
        if token in NEGATION_WORDS:
            negate = True
            processed_tokens.append(token)
        elif negate and token not in string.punctuation:
            processed_tokens.append(token + '_neg')
            negate = False  # Reset after one negated word
        else:
            if token not in stop_words and len(token) > 1:
                lemma = lemmatizer.lemmatize(token)
                processed_tokens.append(lemma)

    return ' '.join(processed_tokens)


# ─── Load Dataset ─────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'sample_reviews.csv')
MODEL_DIR  = os.path.dirname(__file__)

print("📂 Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"   Total samples: {len(df)}")
print(f"   Label distribution:\n{df['sentiment'].value_counts()}\n")

# ─── Preprocess ───────────────────────────────────────────────────────────────
print("🧹 Preprocessing text...")
df['clean_text'] = df['review_text'].apply(preprocess)

# ─── Feature Extraction via TF-IDF ───────────────────────────────────────────
print("🔢 Vectorizing with TF-IDF...")
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),      # Unigrams + bigrams
    sublinear_tf=True,       # Apply log normalization
    min_df=1,
)

X = vectorizer.fit_transform(df['clean_text'])
y = df['sentiment']

# ─── Train / Test Split ───────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ─── Logistic Regression Classifier ──────────────────────────────────────────
print("🤖 Training Logistic Regression model...")
model = LogisticRegression(
    max_iter=1000,
    class_weight='balanced',  # Handle class imbalance
    C=1.0,
    solver='lbfgs',
)
model.fit(X_train, y_train)

# ─── Evaluation ───────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Training complete!")
print(f"   Accuracy: {accuracy * 100:.1f}%")
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))

# ─── Top Keywords Extraction ──────────────────────────────────────────────────
def get_top_keywords(sentiment_label: str, top_n: int = 10) -> list:
    """Extract top TF-IDF keywords for a given sentiment class."""
    subset = df[df['sentiment'] == sentiment_label]['clean_text']
    if subset.empty:
        return []
    sub_vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    sub_X   = sub_vec.fit_transform(subset)
    scores  = np.asarray(sub_X.mean(axis=0)).flatten()
    indices = scores.argsort()[::-1][:top_n]
    return [sub_vec.get_feature_names_out()[i] for i in indices]

print("\n🔑 Top 10 Positive Keywords:", get_top_keywords('positive'))
print("🔑 Top 10 Negative Keywords:", get_top_keywords('negative'))
print("🔑 Top 10 Neutral  Keywords:", get_top_keywords('neutral'))

# ─── Save Model & Vectorizer ──────────────────────────────────────────────────
model_path = os.path.join(MODEL_DIR, 'sentiment_model.pkl')
vec_path   = os.path.join(MODEL_DIR, 'vectorizer.pkl')

joblib.dump(model,      model_path)
joblib.dump(vectorizer, vec_path)
print(f"\n💾 Model saved     → {model_path}")
print(f"💾 Vectorizer saved → {vec_path}")
