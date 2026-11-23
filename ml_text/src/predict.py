"""Load trained artifacts once and predict an emotion for a text."""

import os

import joblib

from src.preprocessing import clean_text


class EmotionPredictor:
    def __init__(self, model_dir: str = "models"):
        self.model = joblib.load(os.path.join(model_dir, "model.pkl"))
        self.vectorizer = joblib.load(os.path.join(model_dir, "vectorizer.pkl"))
        self.label_encoder = joblib.load(os.path.join(model_dir, "label_encoder.pkl"))

    @property
    def classes(self):
        return list(self.label_encoder.classes_)

    def predict(self, text: str) -> dict:
        cleaned = clean_text(text)
        features = self.vectorizer.transform([cleaned])
        label = self.label_encoder.inverse_transform(self.model.predict(features))[0]
        result = {"emotion": str(label), "cleaned_text": cleaned}
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(features)[0]
            order = proba.argsort()[::-1]
            result["confidence"] = float(proba[order[0]])
            result["top_3"] = [
                {"emotion": str(self.label_encoder.classes_[i]), "probability": float(proba[i])}
                for i in order[:3]
            ]
        return result
