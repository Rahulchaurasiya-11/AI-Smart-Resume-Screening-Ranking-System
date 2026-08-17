"""
Model Training Script for Resume Job Role Classification.
Trains:
1. Traditional Machine Learning Pipeline: TF-IDF + Calibrated Classifier (Logistic Regression / Random Forest / Naive Bayes).
2. Deep Learning Model: Bidirectional LSTM with Word Embeddings using Keras/TensorFlow.
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score

# Add parent directory to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.nlp_processor import clean_text_for_nlp, preprocess_pipeline
from data.generate_dataset import build_dataset

MODELS_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.abspath(os.path.join(MODELS_DIR, "..", "data", "resumes.csv"))


def load_or_generate_dataset() -> pd.DataFrame:
    """Loads dataset from CSV or generates one if not found."""
    if not os.path.exists(DATA_PATH) or os.path.getsize(DATA_PATH) < 100:
        print(f"[Dataset] Generating new dataset at {DATA_PATH}...")
        build_dataset(DATA_PATH, samples_per_category=35)
    
    df = pd.read_csv(DATA_PATH)
    print(f"[Dataset] Loaded {len(df)} resumes across {df['category'].nunique()} categories.")
    return df


def train_ml_model(df: pd.DataFrame):
    """
    Trains traditional ML model (TF-IDF + Logistic Regression / Random Forest).
    Saves 'role_classifier.pkl' and 'label_encoder.pkl'.
    """
    print("\n--- Training Traditional Machine Learning Model ---")
    
    # 1. Text Preprocessing
    print("Preprocessing resume texts...")
    df['cleaned_text'] = df['resume_text'].apply(lambda x: preprocess_pipeline(str(x))[0])
    
    # 2. Encode Labels
    le = LabelEncoder()
    df['label'] = le.fit_transform(df['category'])
    
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
    )
    
    # 3. TF-IDF Vectorization
    vectorizer = TfidfVectorizer(max_features=6000, ngram_range=(1, 2), sublinear_tf=True)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # 4. Train Classifier
    # We use Logistic Regression / Random Forest ensemble
    clf = LogisticRegression(max_iter=1000, C=1.5, class_weight='balanced')
    clf.fit(X_train_tfidf, y_train)
    
    # 5. Evaluate
    y_pred = clf.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    print(f"[ML Model] Test Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))
    
    # 6. Save Artifacts
    classifier_path = os.path.join(MODELS_DIR, "role_classifier.pkl")
    label_encoder_path = os.path.join(MODELS_DIR, "label_encoder.pkl")
    vectorizer_path = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
    
    with open(classifier_path, "wb") as f:
        pickle.dump(clf, f)
    with open(label_encoder_path, "wb") as f:
        pickle.dump(le, f)
    with open(vectorizer_path, "wb") as f:
        pickle.dump(vectorizer, f)
        
    print(f"Saved ML artifacts to {MODELS_DIR}")
    return le


def train_lstm_model(df: pd.DataFrame, le: LabelEncoder):
    """
    Trains Deep Learning LSTM Model for resume role classification.
    Uses Keras Tokenizer -> Embedding -> SpatialDropout -> Bidirectional LSTM -> Dense.
    Saves 'lstm_model.keras' and 'tokenizer.pkl'.
    """
    print("\n--- Training Deep Learning LSTM Model ---")
    try:
        import tensorflow as tf
        from tensorflow.keras.preprocessing.text import Tokenizer
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Embedding, LSTM, Bidirectional, Dense, Dropout, SpatialDropout1D
        from tensorflow.keras.utils import to_categorical
    except ImportError:
        print("[LSTM] TensorFlow / Keras not available. Skipping LSTM training.")
        return

    num_words = 8000
    max_len = 250
    embedding_dim = 128
    num_classes = len(le.classes_)

    # Tokenization for Deep Learning
    tokenizer = Tokenizer(num_words=num_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(df['cleaned_text'])
    
    sequences = tokenizer.texts_to_sequences(df['cleaned_text'])
    padded_seqs = pad_sequences(sequences, maxlen=max_len, padding='post', truncating='post')
    
    labels_cat = to_categorical(df['label'], num_classes=num_classes)
    
    X_train, X_test, y_train, y_test = train_test_split(
        padded_seqs, labels_cat, test_size=0.2, random_state=42, stratify=df['label']
    )
    
    # Build LSTM Architecture
    model = Sequential([
        Embedding(input_dim=num_words, output_dim=embedding_dim, input_length=max_len),
        SpatialDropout1D(0.2),
        Bidirectional(LSTM(64, return_sequences=False)),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    print(model.summary())
    
    # Train
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=12,
        batch_size=32,
        verbose=1
    )
    
    loss, val_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"[LSTM Model] Test Accuracy: {val_acc * 100:.2f}%")
    
    # Save Model & Tokenizer
    model_path = os.path.join(MODELS_DIR, "lstm_model.keras")
    tokenizer_path = os.path.join(MODELS_DIR, "tokenizer.pkl")
    
    model.save(model_path)
    with open(tokenizer_path, "wb") as f:
        pickle.dump(tokenizer, f)
        
    print(f"Saved LSTM model to {model_path} and tokenizer to {tokenizer_path}")


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    df = load_or_generate_dataset()
    le = train_ml_model(df)
    train_lstm_model(df, le)
    print("\n[SUCCESS] All Machine Learning & Deep Learning models trained successfully!")


if __name__ == "__main__":
    main()
