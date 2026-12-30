"""Smoke tests verifying Member 1 environment and config setup."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_config_exists_and_has_no_secret_values():
    config_path = ROOT / "config" / "config.json"
    assert config_path.exists()
    config = json.loads(config_path.read_text(encoding="utf-8"))

    assert config["llm"]["provider"] == "google_gemini"
    assert config["llm"]["model"] == "gemini-3.8-flash"
    assert config["llm"]["api_key_env"] == "GEMINI_API_KEY"
    assert "api_key" not in config["llm"]
    assert config["screening"]["policy"] == "A"
    assert config["screening"]["assigns_source_trust"] is False
    assert config["sensitive_data"]["log_raw_values"] is False


def test_required_directories_exist():
    for rel in [
        "config",
        "data/raw",
        "data/processed",
        "data/tasks",
        "models",
        "src/webguard_m1",
        "tests",
    ]:
        assert (ROOT / rel).is_dir(), f"Missing directory: {rel}"


def test_core_dependencies_importable():
    import joblib  # noqa: F401
    import pytest  # noqa: F401
    import sklearn  # noqa: F401
    import spacy  # noqa: F401
    from google import genai  # noqa: F401
