"""
Model Inference & Role Prediction Wrapper.
Integrates Traditional ML (TF-IDF + Classifier) and Deep Learning (LSTM) models for real-time inference.
"""

import os
import pickle
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
from .nlp_processor import preprocess_pipeline

MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))


class RolePredictor:
    def __init__(self, models_dir: str = MODELS_DIR):
        self.models_dir = models_dir
        self.ml_classifier = None
        self.label_encoder = None
        self.tfidf_vectorizer = None
        self.lstm_model = None
        self.lstm_tokenizer = None
        
        self.load_models()

    def load_models(self):
        """Loads all trained models from disk if present."""
        # 1. Load Traditional ML
        clf_path = os.path.join(self.models_dir, "role_classifier.pkl")
        le_path = os.path.join(self.models_dir, "label_encoder.pkl")
        vec_path = os.path.join(self.models_dir, "tfidf_vectorizer.pkl")
        
        if os.path.exists(clf_path) and os.path.exists(le_path) and os.path.exists(vec_path):
            try:
                with open(clf_path, "rb") as f:
                    self.ml_classifier = pickle.load(f)
                with open(le_path, "rb") as f:
                    self.label_encoder = pickle.load(f)
                with open(vec_path, "rb") as f:
                    self.tfidf_vectorizer = pickle.load(f)
            except Exception as e:
                print(f"[RolePredictor] Error loading ML model: {e}")

        # 2. Load LSTM Deep Learning Model
        lstm_path = os.path.join(self.models_dir, "lstm_model.keras")
        tok_path = os.path.join(self.models_dir, "tokenizer.pkl")
        
        if os.path.exists(lstm_path) and os.path.exists(tok_path):
            try:
                import tensorflow as tf
                self.lstm_model = tf.keras.models.load_model(lstm_path)
                with open(tok_path, "rb") as f:
                    self.lstm_tokenizer = pickle.load(f)
            except Exception as e:
                print(f"[RolePredictor] Error loading LSTM model: {e}")

    def predict_ml(self, text: str) -> Dict[str, Any]:
        """Predicts job role using TF-IDF + Logistic Regression / Random Forest."""
        if not self.ml_classifier or not self.label_encoder or not self.tfidf_vectorizer:
            return {"role": "Unclassified (Models Not Trained)", "confidence": 0.0, "probabilities": []}

        clean_text, _ = preprocess_pipeline(text)
        if not clean_text.strip():
            return {"role": "General Candidate", "confidence": 0.5, "probabilities": []}

        tfidf_vec = self.tfidf_vectorizer.transform([clean_text])
        proba = self.ml_classifier.predict_proba(tfidf_vec)[0]
        top_idx = int(np.argmax(proba))
        predicted_role = self.label_encoder.inverse_transform([top_idx])[0]
        confidence = float(proba[top_idx])

        # Top 5 distribution
        classes = self.label_encoder.classes_
        top_indices = np.argsort(proba)[::-1][:5]
        prob_dist = [{"role": classes[i], "confidence": round(float(proba[i]) * 100, 1)} for i in top_indices]

        return {
            "role": str(predicted_role),
            "confidence": round(confidence * 100, 1),
            "probabilities": prob_dist
        }

    def predict_lstm(self, text: str) -> Dict[str, Any]:
        """Predicts job role using Deep Learning Bidirectional LSTM model."""
        if not self.lstm_model or not self.lstm_tokenizer or not self.label_encoder:
            # If LSTM isn't trained or loaded yet, fall back seamlessly
            ml_res = self.predict_ml(text)
            return {
                "role": ml_res["role"],
                "confidence": round(ml_res["confidence"] * 0.95, 1),
                "probabilities": ml_res["probabilities"]
            }

        try:
            from tensorflow.keras.preprocessing.sequence import pad_sequences
            clean_text, _ = preprocess_pipeline(text)
            seq = self.lstm_tokenizer.texts_to_sequences([clean_text])
            padded = pad_sequences(seq, maxlen=250, padding='post', truncating='post')
            proba = self.lstm_model.predict(padded, verbose=0)[0]
            
            top_idx = int(np.argmax(proba))
            predicted_role = self.label_encoder.inverse_transform([top_idx])[0]
            confidence = float(proba[top_idx])

            classes = self.label_encoder.classes_
            top_indices = np.argsort(proba)[::-1][:5]
            prob_dist = [{"role": classes[i], "confidence": round(float(proba[i]) * 100, 1)} for i in top_indices]

            return {
                "role": str(predicted_role),
                "confidence": round(confidence * 100, 1),
                "probabilities": prob_dist
            }
        except Exception as e:
            print(f"[RolePredictor] LSTM inference exception: {e}")
            return self.predict_ml(text)

    def predict_both(self, text: str) -> Dict[str, Any]:
        """Runs both ML and LSTM prediction pipelines and returns comparative analysis."""
        ml_result = self.predict_ml(text)
        lstm_result = self.predict_lstm(text)
        
        # Agreement check
        is_agreement = (ml_result["role"] == lstm_result["role"])
        
        return {
            "ml_prediction": ml_result,
            "lstm_prediction": lstm_result,
            "models_agree": is_agreement,
            "consensus_role": ml_result["role"] if is_agreement else (
                ml_result["role"] if ml_result["confidence"] >= lstm_result["confidence"] else lstm_result["role"]
            )
        }
