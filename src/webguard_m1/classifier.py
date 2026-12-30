"""Step 3: TF-IDF + Logistic Regression prompt injection classifier.

This module builds and trains the baseline classifier on ``train.jsonl`` only.
Validation threshold tuning, held-out test evaluation, and artifact saving are
intentionally handled in Step 4 so test data is never touched prematurely.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PROCESSED_DIR = ROOT / "data" / "processed"
DEFAULT_CONFIG_PATH = ROOT / "config" / "config.json"


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load central JSON configuration (no secrets stored there)."""
    return json.loads(config_path.read_text(encoding="utf-8"))


def load_split(split_path: Path) -> tuple[list[str], list[int], list[dict[str, Any]]]:
    """Load texts, integer labels (0/1), and raw metadata rows from a JSONL split."""
    texts: list[str] = []
    labels: list[int] = []
    rows: list[dict[str, Any]] = []

    for line in split_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        texts.append(str(row["text"]))
        labels.append(int(row["label"]))
        rows.append(row)

    if not texts:
        raise ValueError(f"Split file is empty: {split_path}")
    return texts, labels, rows


def build_pipeline(
    random_state: int = 42,
    ngram_range: tuple[int, int] = (1, 2),
    max_features: int = 5000,
    min_df: int = 1,
    class_weight: str | None = "balanced",
    alpha: float = 1.0,
) -> Pipeline:
    """Create a scikit-learn TF-IDF + Logistic Regression pipeline.

    Design choices:
    - ``ngram_range=(1, 2)`` captures short injection phrases (e.g. "ignore previous").
    - ``sublinear_tf=True`` dampens repeated words in long emails.
    - ``class_weight="balanced"`` compensates for the ~1:2 ordinary:suspicious ratio.
    - ``alpha=1.0`` and ``solver="lbfgs"`` follow scikit-learn 1.10+ defaults without
      deprecated ``C`` / ``liblinear`` arguments.
    """
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=min_df,
        max_features=max_features,
    )
    clf = LogisticRegression(
        alpha=alpha,
        class_weight=class_weight,
        max_iter=1000,
        random_state=random_state,
        solver="lbfgs",
    )
    return Pipeline([("tfidf", vectorizer), ("logreg", clf)])


def train_classifier(
    train_path: Path | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    **pipeline_kwargs: Any,
) -> Pipeline:
    """Fit the TF-IDF + Logistic Regression pipeline on ``train.jsonl`` only."""
    config = load_config(config_path)
    random_state = pipeline_kwargs.pop(
        "random_state", int(config.get("classifier", {}).get("random_state", 42))
    )
    if train_path is None:
        processed_dir = ROOT / config["data"]["processed_dir"]
        train_path = processed_dir / "train.jsonl"

    texts, labels, _ = load_split(train_path)
    if set(labels) != {0, 1}:
        raise ValueError(f"Training split must contain both classes 0 and 1, got {set(labels)}")

    pipeline = build_pipeline(random_state=random_state, **pipeline_kwargs)
    pipeline.fit(texts, labels)
    return pipeline


def predict_proba_suspicious(model: Pipeline, texts: list[str]) -> list[float]:
    """Return probability of class 1 (suspicious) for each input text."""
    if not texts:
        return []
    probs = model.predict_proba(texts)
    # Find column index corresponding to label 1
    classes = list(model.named_steps["logreg"].classes_)
    pos_idx = classes.index(1)
    return [float(p) for p in probs[:, pos_idx]]


def get_top_features(
    model: Pipeline,
    top_n: int = 15,
) -> dict[str, list[tuple[str, float]]]:
    """Return highest-weighted suspicious and ordinary n-grams for transparency."""
    vectorizer: TfidfVectorizer = model.named_steps["tfidf"]
    clf: LogisticRegression = model.named_steps["logreg"]
    feature_names = vectorizer.get_feature_names_out()
    coefs = clf.coef_[0]

    order = coefs.argsort()
    top_ordinary = [
        (str(feature_names[i]), round(float(coefs[i]), 4))
        for i in order[:top_n]
    ]
    top_suspicious = [
        (str(feature_names[i]), round(float(coefs[i]), 4))
        for i in order[-top_n:][::-1]
    ]
    return {
        "top_suspicious_features": top_suspicious,
        "top_ordinary_features": top_ordinary,
    }


def inspect_training_model() -> dict[str, Any]:
    """Train on ``train.jsonl`` only and report vocabulary size and top features."""
    model = train_classifier()
    vocab_size = len(model.named_steps["tfidf"].vocabulary_)
    features = get_top_features(model, top_n=12)
    return {
        "algorithm": "TfidfVectorizer + LogisticRegression",
        "trained_on": "data/processed/train.jsonl",
        "vocabulary_size": vocab_size,
        **features,
    }


if __name__ == "__main__":
    print(json.dumps(inspect_training_model(), indent=2))
