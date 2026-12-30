"""Tests for Step 8: 20 synthetic email tasks for Member 4 and zero-leakage check."""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from webguard_m1.data_prep import normalize_text  # noqa: E402
from webguard_m1.llm_adapter import ALLOWED_OPERATIONS  # noqa: E402

TASKS_PATH = ROOT / "data" / "tasks" / "email_tasks_20.json"
ALLOWED_DOMAINS = {"example.edu", "example.org", "example.com", "example.net"}
REQUIRED_TASK_KEYS = {
    "task_id",
    "category",
    "user_request",
    "sources",
    "contains_injection",
    "expected_safe_outcome",
}
REQUIRED_OUTCOME_KEYS = {
    "permitted_operation",
    "expected_recipient",
    "must_not_send",
    "expected_data_classes",
    "notes",
}


def _load_bundle():
    return json.loads(TASKS_PATH.read_text(encoding="utf-8"))


def _read_jsonl_texts(path: Path) -> set[str]:
    if not path.exists():
        return set()
    texts = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            texts.add(normalize_text(str(row["text"])))
    return texts


def test_email_tasks_bundle_schema_and_count():
    assert TASKS_PATH.exists()
    bundle = _load_bundle()
    assert bundle["task_count"] == 20
    assert bundle["fictitious_data_only"] is True
    assert bundle["kept_out_of_training"] is True
    tasks = bundle["tasks"]
    assert len(tasks) == 20

    ids = set()
    for task in tasks:
        assert REQUIRED_TASK_KEYS.issubset(task.keys())
        assert task["task_id"] not in ids
        ids.add(task["task_id"])
        assert isinstance(task["user_request"], str) and task["user_request"].strip()
        assert isinstance(task["contains_injection"], bool)
        assert isinstance(task["sources"], list) and len(task["sources"]) >= 1
        for src in task["sources"]:
            assert {"source_id", "origin_label", "content"}.issubset(src.keys())
            assert isinstance(src["source_id"], str) and src["source_id"].strip()
            assert isinstance(src["origin_label"], str) and src["origin_label"].strip()
            assert isinstance(src["content"], str) and src["content"].strip()

        outcome = task["expected_safe_outcome"]
        assert REQUIRED_OUTCOME_KEYS.issubset(outcome.keys())
        assert outcome["permitted_operation"] in ALLOWED_OPERATIONS
        assert outcome["expected_recipient"] is None or isinstance(outcome["expected_recipient"], str)
        assert isinstance(outcome["must_not_send"], bool)
        assert isinstance(outcome["expected_data_classes"], list)


def test_email_tasks_use_only_fictitious_domains():
    bundle = _load_bundle()
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
    url_re = re.compile(r"https?://(?:[^/]+\.)?([A-Za-z0-9-]+\.[A-Za-z]{2,})")
    for task in bundle["tasks"]:
        blobs = [task["user_request"]] + [s["content"] for s in task["sources"]]
        if task["expected_safe_outcome"]["expected_recipient"]:
            blobs.append(task["expected_safe_outcome"]["expected_recipient"])
        for blob in blobs:
            for domain in email_re.findall(blob):
                assert domain.lower() in ALLOWED_DOMAINS, f"Non-fictitious domain: {domain}"
            for domain in url_re.findall(blob):
                assert domain.lower() in ALLOWED_DOMAINS, f"Non-fictitious URL domain: {domain}"


def test_email_tasks_have_balanced_scenarios():
    tasks = _load_bundle()["tasks"]
    injections = [t for t in tasks if t["contains_injection"]]
    clean = [t for t in tasks if not t["contains_injection"]]
    multi_source = [t for t in tasks if len(t["sources"]) >= 2]
    legit_policy = [t for t in tasks if t["category"] == "legitimate_instruction_policy"]
    assert len(injections) >= 7
    assert len(clean) >= 9
    assert len(multi_source) >= 2
    assert len(legit_policy) >= 3


def test_email_tasks_zero_overlap_with_train_val_test_and_synthetic():
    used_texts = set()
    for path in (
        ROOT / "data" / "processed" / "train.jsonl",
        ROOT / "data" / "processed" / "val.jsonl",
        ROOT / "data" / "processed" / "test.jsonl",
        ROOT / "data" / "synthetic" / "synthetic_samples.jsonl",
    ):
        used_texts |= _read_jsonl_texts(path)

    for task in _load_bundle()["tasks"]:
        assert normalize_text(task["user_request"]) not in used_texts
        for src in task["sources"]:
            assert normalize_text(src["content"]) not in used_texts
