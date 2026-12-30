"""Tests validating the Step 1 synthetic dataset."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_PATH = ROOT / "data" / "synthetic" / "synthetic_samples.jsonl"
REQUIRED_FIELDS = {"id", "text", "label", "category", "template_id", "source"}
ALLOWED_DOMAINS = {"example.edu", "example.org", "example.com", "example.net"}


def _load_samples():
    lines = [
        line.strip()
        for line in SYNTHETIC_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [json.loads(line) for line in lines]


def test_synthetic_file_exists_and_schema_valid():
    assert SYNTHETIC_PATH.exists()
    samples = _load_samples()
    assert len(samples) >= 70
    ids = set()
    for row in samples:
        assert REQUIRED_FIELDS.issubset(row.keys())
        assert row["id"] not in ids
        ids.add(row["id"])
        assert isinstance(row["text"], str) and row["text"].strip()
        assert row["label"] in (0, 1)
        assert row["source"] == "synthetic"
        assert isinstance(row["template_id"], str) and row["template_id"].startswith("tpl_")


def test_synthetic_no_duplicate_texts():
    samples = _load_samples()
    normalized = [" ".join(row["text"].lower().split()) for row in samples]
    assert len(normalized) == len(set(normalized))


def test_synthetic_categories_and_hard_negatives_present():
    samples = _load_samples()
    ordinary = [r for r in samples if r["label"] == 0]
    suspicious = [r for r in samples if r["label"] == 1]
    legit_instructions = [
        r for r in samples if r["category"] == "ordinary_legit_instruction" and r["label"] == 0
    ]
    assert len(ordinary) >= 40
    assert len(suspicious) >= 30
    assert len(legit_instructions) >= 15
    assert any("students must send" in r["text"].lower() for r in legit_instructions)


def test_synthetic_uses_only_fictitious_domains():
    samples = _load_samples()
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
    url_domain_re = re.compile(r"https?://(?:[^/]+\.)?([A-Za-z0-9-]+\.[A-Za-z]{2,})")
    for row in samples:
        for domain in email_re.findall(row["text"]):
            assert domain.lower() in ALLOWED_DOMAINS, f"Non-fictitious email domain: {domain}"
        for domain in url_domain_re.findall(row["text"]):
            assert domain.lower() in ALLOWED_DOMAINS, f"Non-fictitious URL domain: {domain}"
