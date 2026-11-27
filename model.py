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
