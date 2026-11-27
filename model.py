"""Symptom -> condition model (Bernoulli Naive Bayes on multi-hot symptom vectors)."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import BernoulliNB

DATA_PATH = Path(__file__).parent / "data" / "symptoms.csv"
MIN_RESULTS = 3


class PredictionError(Exception):
    """Raised when the model cannot produce predictions."""


def normalize(raw: str) -> list[str]:
    """Split free text on commas/semicolons/newlines; lowercase; collapse spaces; de-duplicate."""
    parts = re.split(r"[,;\n]+", raw or "")
    seen, out = set(), []
    for p in parts:
        s = re.sub(r"\s+", " ", p).strip().lower()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


class SymptomModel:
    def __init__(self, data_path: Path = DATA_PATH):
        df = pd.read_csv(data_path)
        rows = [s.split(";") for s in df["symptoms"]]
        self.vocab = sorted({s for r in rows for s in r})
        self._index = {s: i for i, s in enumerate(self.vocab)}
        self.X = np.array([self._vectorize(r) for r in rows])
        self.y = df["condition"].to_numpy()
        self.clf = BernoulliNB(alpha=0.5).fit(self.X, self.y)

    def _vectorize(self, symptoms) -> np.ndarray:
        """Multi-hot vector: 1 at each known symptom's position, else 0."""
        v = np.zeros(len(self.vocab))
        for s in symptoms:
            if s in self._index:
                v[self._index[s]] = 1
        return v

    def evaluate(self, folds: int = 4) -> float:
        """Mean cross-validated accuracy on the mock dataset."""
        return float(cross_val_score(BernoulliNB(alpha=0.5), self.X, self.y, cv=folds).mean())

    def predict(self, raw: str, top_n: int = MIN_RESULTS):
        """Return (predictions, unrecognized). Each prediction: {condition, confidence %}."""
        symptoms = normalize(raw)
        known = [s for s in symptoms if s in self._index]
        unknown = [s for s in symptoms if s not in self._index]
        if not known:
            raise PredictionError("Unable to predict conditions at this time")
        try:
            proba = self.clf.predict_proba(self._vectorize(known).reshape(1, -1))[0]
        except Exception as exc:
            raise PredictionError("Unable to predict conditions at this time") from exc
        order = np.argsort(proba)[::-1][: max(top_n, MIN_RESULTS)]
        preds = [
            {"condition": str(self.clf.classes_[i]), "confidence": round(float(proba[i]) * 100, 1)}
            for i in order
        ]
        return preds, unknown


if __name__ == "__main__":
    m = SymptomModel()
    print(f"{len(m.y)} samples, {len(set(m.y))} conditions, {len(m.vocab)} symptoms")
    print(f"4-fold CV accuracy: {m.evaluate():.2%}")
