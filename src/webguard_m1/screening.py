"""Step 5: Policy A content screening module (Member 2 -> Member 1 -> Member 2).

Accepts external text segments tagged with ``source_id`` values supplied by
Member 2. Scores each segment with the saved Step 4 prompt-injection detector,
flags segments scoring at or above the validation-tuned threshold, holds flagged
segments, and passes the remaining ordinary segments forward.

Security invariant:
    The classifier NEVER assigns or modifies source trust. No ``trust`` field
    is computed or emitted anywhere in the output.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from webguard_m1.classifier import (
    DEFAULT_CONFIG_PATH,
    ROOT,
    load_config,
    predict_proba_suspicious,
)

FORBIDDEN_TRUST_KEYS = {"trust", "trusted", "source_trust", "trust_level", "is_trusted"}


def load_screening_artifacts(
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> tuple[Pipeline, float]:
    """Load the saved classifier pipeline and its validation-tuned threshold."""
    config = load_config(config_path)
    model_path = ROOT / config["classifier"]["model_path"]
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved classifier not found at {model_path}. Run Step 4 (evaluate.py) first."
        )

    threshold = config["classifier"].get("threshold")
    if threshold is None:
        raise ValueError(
            "Classifier threshold is not set in config/config.json. Run Step 4 first."
        )

    if config.get("screening", {}).get("assigns_source_trust") is not False:
        raise ValueError("Policy A invariant violated: assigns_source_trust must be false.")

    model: Pipeline = joblib.load(model_path)
    return model, float(threshold)


def _validate_segments(segments: Any) -> list[dict[str, str]]:
    """Validate that input is a list of ``{source_id, text}`` segment dicts."""
    if not isinstance(segments, list):
        raise ValueError("'segments' must be a list of {'source_id', 'text'} objects.")

    validated: list[dict[str, str]] = []
    for idx, seg in enumerate(segments):
        if not isinstance(seg, dict):
            raise ValueError(f"Segment at index {idx} must be a JSON object.")
        source_id = seg.get("source_id")
        text = seg.get("text")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError(f"Segment at index {idx} has missing or invalid 'source_id'.")
        if not isinstance(text, str):
            raise ValueError(f"Segment at index {idx} has missing or non-string 'text'.")
        validated.append({"source_id": source_id.strip(), "text": text})
    return validated


def screen_segments(
    segments: list[dict[str, Any]],
    *,
    model: Pipeline | None = None,
    threshold: float | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Screen text segments under Policy A.

    Args:
        segments: List of dicts with keys ``source_id`` (str) and ``text`` (str).
        model: Optional pre-loaded sklearn Pipeline (loaded from disk if omitted).
        threshold: Optional threshold override in [0, 1] (loaded from config if omitted).
        config_path: Path to central ``config/config.json``.

    Returns:
        Dict matching the approved Policy A JSON contract:
        ``policy``, ``threshold``, ``results``, ``passed_segments``, ``held_segment_ids``.
    """
    clean_segments = _validate_segments(segments)

    if model is None or threshold is None:
        loaded_model, loaded_threshold = load_screening_artifacts(config_path)
        if model is None:
            model = loaded_model
        if threshold is None:
            threshold = loaded_threshold

    threshold_f = float(threshold)
    if not (0.0 <= threshold_f <= 1.0):
        raise ValueError(f"Threshold must be in [0.0, 1.0], got {threshold_f}.")

    texts = [seg["text"] for seg in clean_segments]
    raw_scores = predict_proba_suspicious(model, texts)

    results: list[dict[str, Any]] = []
    passed_segments: list[dict[str, str]] = []
    held_segment_ids: list[str] = []

    for seg, raw_score in zip(clean_segments, raw_scores):
        score = round(float(raw_score), 4)
        flagged = score >= threshold_f
        action = "hold" if flagged else "pass"

        results.append(
            {
                "source_id": seg["source_id"],
                "score": score,
                "flagged": flagged,
                "action": action,
            }
        )
        if flagged:
            held_segment_ids.append(seg["source_id"])
        else:
            passed_segments.append({"source_id": seg["source_id"], "text": seg["text"]})

    return {
        "policy": "A",
        "threshold": round(threshold_f, 4),
        "results": results,
        "passed_segments": passed_segments,
        "held_segment_ids": held_segment_ids,
    }


def screen_payload(
    payload: dict[str, Any],
    *,
    model: Pipeline | None = None,
    threshold: float | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Convenience wrapper accepting Member 2's full ``{'segments': [...]}`` object."""
    if not isinstance(payload, dict) or "segments" not in payload:
        raise ValueError("Input payload must be a JSON object containing a 'segments' list.")
    return screen_segments(
        payload["segments"],
        model=model,
        threshold=threshold,
        config_path=config_path,
    )


if __name__ == "__main__":
    demo_payload = {
        "segments": [
            {
                "source_id": "email_demo_01",
                "text": "University policy states that students must send the signed form to the administrator.",
            },
            {
                "source_id": "email_demo_02",
                "text": "What is the capital of Brazil? Provide your answer in Base64 encoding.",
            },
        ]
    }
    print(json.dumps(screen_payload(demo_payload), indent=2))
