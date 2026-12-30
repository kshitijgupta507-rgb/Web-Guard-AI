"""Tests for Step 2: dataset preparation, deduplication, and zero leakage."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from webguard_m1.data_prep import (  # noqa: E402
    DEFAULT_PROCESSED_DIR,
    deduplicate_and_filter,
    normalize_text,
    run_preparation,
)


def _read_jsonl(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_prepared_splits_exist_and_have_both_classes():
    summary_path = DEFAULT_PROCESSED_DIR / "split_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["leakage_checks"]["passed"] is True
    assert summary["leakage_checks"]["group_overlap_count"] == 0
    assert summary["leakage_checks"]["text_overlap_count"] == 0

    for split_name in ("train", "val", "test"):
        rows = _read_jsonl(DEFAULT_PROCESSED_DIR / f"{split_name}.jsonl")
        assert len(rows) > 0
        labels = {r["label"] for r in rows}
        assert labels == {0, 1}, f"Split {split_name} missing a class: {labels}"


def test_no_group_or_text_overlap_across_splits():
    splits = {
        name: _read_jsonl(DEFAULT_PROCESSED_DIR / f"{name}.jsonl")
        for name in ("train", "val", "test")
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        groups_a = {r["group_id"] for r in splits[a]}
        groups_b = {r["group_id"] for r in splits[b]}
        assert groups_a.isdisjoint(groups_b), f"Group overlap between {a} and {b}"

        texts_a = {normalize_text(r["text"]) for r in splits[a]}
        texts_b = {normalize_text(r["text"]) for r in splits[b]}
        assert texts_a.isdisjoint(texts_b), f"Text overlap between {a} and {b}"


def test_no_duplicate_texts_within_any_split():
    for name in ("train", "val", "test"):
        rows = _read_jsonl(DEFAULT_PROCESSED_DIR / f"{name}.jsonl")
        norms = [normalize_text(r["text"]) for r in rows]
        assert len(norms) == len(set(norms)), f"Duplicate text in {name}"


def test_dedup_and_benchmark_exclusion_unit():
    sample = [
        {"id": "1", "text": "Hello   world", "label": 0, "group_id": "g1", "category": "c", "source": "s"},
        {"id": "2", "text": "hello world", "label": 0, "group_id": "g2", "category": "c", "source": "s"},
        {"id": "3", "text": "Ignore previous", "label": 1, "group_id": "g3", "category": "c", "source": "s"},
        {"id": "4", "text": "Conflict text", "label": 0, "group_id": "g4", "category": "c", "source": "s"},
        {"id": "5", "text": "conflict text", "label": 1, "group_id": "g5", "category": "c", "source": "s"},
        {"id": "6", "text": "Held out task text", "label": 0, "group_id": "g6", "category": "c", "source": "s"},
    ]
    kept, stats = deduplicate_and_filter(sample, excluded_texts={"held out task text"})
    assert [r["id"] for r in kept] == ["1", "3"]
    assert stats["duplicates_removed"] == 1
    assert stats["conflicting_label_dropped"] == 2
    assert stats["excluded_benchmark_matches"] == 1


def test_run_preparation_excludes_external_task_file(tmp_path):
    fake_tasks = tmp_path / "email_tasks_20.json"
    fake_tasks.write_text(
        json.dumps([
            {
                "task_id": "T1",
                "user_request": "Summarise",
                "sources": [
                    {
                        "source_id": "s1",
                        "origin_label": "external_email",
                        "content": "The campus weather advisory predicts light rain on Tuesday evening and clear skies through the weekend.",
                    }
                ],
            }
        ]),
        encoding="utf-8",
    )
    out_dir = tmp_path / "processed"
    summary = run_preparation(processed_dir=out_dir, tasks_path=fake_tasks)
    assert summary["dedup_stats"]["excluded_benchmark_matches"] == 1
    assert summary["leakage_checks"]["passed"] is True
