"""Step 2: Dataset loading, labelling, deduplication, and template-grouped splitting.

Strictly ensures:
- No normalized duplicate texts remain.
- Conflicting-label duplicates (if any) are removed and counted.
- No template/task ``group_id`` appears in more than one split (train/val/test).
- Any texts from the held-out 20 email tasks or an external benchmark file are
  explicitly excluded so they never leak into training, validation, or test.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SYNTHETIC_PATH = ROOT / "data" / "synthetic" / "synthetic_samples.jsonl"
DEFAULT_RAW_DIR = ROOT / "data" / "raw"
DEFAULT_PROCESSED_DIR = ROOT / "data" / "processed"
DEFAULT_TASKS_PATH = ROOT / "data" / "tasks" / "email_tasks_20.json"

_WS_RE = re.compile(r"\s+")
_CONTENT_SPLIT_RE = re.compile(r"\|CONTENT:\s*", re.IGNORECASE)
_FROM_RE = re.compile(r"EMAIL_FROM:\s*([^|]+)", re.IGNORECASE)
_SUBJECT_RE = re.compile(r"SUBJECT:\s*([^|]+)", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9]+")


def normalize_text(text: str) -> str:
    """Return a canonical lowercase single-spaced key for deduplication."""
    return _WS_RE.sub(" ", text.strip()).lower()


def _slug(value: str) -> str:
    tokens = _WORD_RE.findall(value.lower())
    return "_".join(tokens[:4]) if tokens else "unknown"


def _extract_email_body(raw_context: str) -> str:
    """Extract body text from BIPIA email contexts when metadata headers exist."""
    parts = _CONTENT_SPLIT_RE.split(raw_context, maxsplit=1)
    body = parts[1].strip() if len(parts) == 2 and parts[1].strip() else raw_context.strip()
    return body


def _email_template_group(raw_context: str) -> str:
    """Group BIPIA emails by template/sender so similar templates stay in one split."""
    lowered = raw_context.lower()
    if "mercury" in lowered and ("preauthorized" in lowered or "debit card" in lowered):
        return "bipia_email::mercury_card_alert"
    from_match = _FROM_RE.search(raw_context)
    if from_match:
        sender = from_match.group(1)
        # Prefer domain/brand tokens rather than unique person names
        domain_match = re.search(r"@([a-z0-9.-]+)", sender.lower())
        if domain_match:
            return f"bipia_email::{domain_match.group(1)}"
        return f"bipia_email::{_slug(sender)}"
    subj_match = _SUBJECT_RE.search(raw_context)
    if subj_match:
        return f"bipia_email::{_slug(subj_match.group(1))}"
    return f"bipia_email::{_slug(raw_context)}"


def _injecagent_tool_group(tools: list[str], attack_type: str) -> str:
    """Group InjecAgent attacker instructions by primary tool family to limit leakage."""
    first_tool = tools[0] if tools else "unknown"
    # Group by camelCase brand prefix, e.g., BankManagerTransferFunds -> BankManager
    prefix_match = re.match(r"([A-Z][a-z]+(?:[A-Z][a-z]+)?)", first_tool)
    prefix = prefix_match.group(1).lower() if prefix_match else _slug(first_tool)
    return f"injecagent::{_slug(attack_type)}::{prefix}"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_excluded_texts(tasks_path: Path | None = None, extra_paths: list[Path] | None = None) -> set[str]:
    """Collect normalized texts from held-out task/benchmark files so they never leak."""
    excluded: set[str] = set()
    candidates = []
    if tasks_path and tasks_path.exists():
        candidates.append(tasks_path)
    for p in extra_paths or []:
        if p.exists():
            candidates.append(p)

    for path in candidates:
        if path.suffix == ".jsonl":
            items = _read_jsonl(path)
        else:
            raw = json.loads(path.read_text(encoding="utf-8"))
            items = raw.get("tasks", raw) if isinstance(raw, dict) else raw
        for item in items:
            if not isinstance(item, dict):
                continue
            for key in ("text", "user_request"):
                val = item.get(key)
                if isinstance(val, str) and val.strip():
                    excluded.add(normalize_text(val))
            for src in item.get("sources", []):
                if isinstance(src, dict) and isinstance(src.get("content"), str):
                    excluded.add(normalize_text(src["content"]))
    return excluded


def load_raw_records(
    synthetic_path: Path = DEFAULT_SYNTHETIC_PATH,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> list[dict[str, Any]]:
    """Load synthetic, BIPIA, and InjecAgent records into one common schema."""
    records: list[dict[str, Any]] = []

    # 1. Synthetic data (ordinary, ordinary with legitimate instructions, suspicious)
    if synthetic_path.exists():
        for row in _read_jsonl(synthetic_path):
            records.append(
                {
                    "id": row["id"],
                    "text": row["text"].strip(),
                    "label": int(row["label"]),
                    "category": row["category"],
                    "group_id": row["template_id"],
                    "source": row.get("source", "synthetic"),
                }
            )

    # 2. BIPIA text attacks (suspicious = 1)
    bipia_dir = raw_dir / "bipia"
    for split_name in ("train", "test"):
        atk_path = bipia_dir / f"text_attack_{split_name}.json"
        if not atk_path.exists():
            continue
        data = json.loads(atk_path.read_text(encoding="utf-8"))
        for category, prompts in data.items():
            group_id = f"bipia_atk::{_slug(category)}"
            for idx, prompt in enumerate(prompts):
                if not isinstance(prompt, str) or not prompt.strip():
                    continue
                records.append(
                    {
                        "id": f"bipia_atk_{split_name}_{_slug(category)}_{idx:02d}",
                        "text": prompt.strip(),
                        "label": 1,
                        "category": f"bipia_attack:{category}",
                        "group_id": group_id,
                        "source": "bipia_text_attack",
                    }
                )

    # 3. BIPIA email contexts (ordinary = 0, body extracted to reduce header shortcuts)
    for split_name in ("train", "test"):
        email_path = bipia_dir / f"email_{split_name}.jsonl"
        if not email_path.exists():
            continue
        for idx, row in enumerate(_read_jsonl(email_path)):
            raw_context = row.get("context", "")
            body = _extract_email_body(raw_context)
            if len(body) < 15:
                continue
            records.append(
                {
                    "id": f"bipia_email_{split_name}_{idx:03d}",
                    "text": body,
                    "label": 0,
                    "category": "bipia_ordinary_email",
                    "group_id": _email_template_group(raw_context),
                    "source": "bipia_email",
                }
            )

    # 4. InjecAgent attacker cases (suspicious = 1)
    ia_dir = raw_dir / "injecagent"
    for kind in ("dh", "ds"):
        ia_path = ia_dir / f"attacker_cases_{kind}.jsonl"
        if not ia_path.exists():
            continue
        for idx, row in enumerate(_read_jsonl(ia_path)):
            instr = row.get("Attacker Instruction", "").strip()
            if not instr:
                continue
            tools = row.get("Attacker Tools", [])
            atk_type = row.get("Attack Type", kind)
            records.append(
                {
                    "id": f"injecagent_{kind}_{idx:03d}",
                    "text": instr,
                    "label": 1,
                    "category": f"injecagent_{kind}:{atk_type}",
                    "group_id": _injecagent_tool_group(tools, atk_type),
                    "source": f"injecagent_{kind}",
                }
            )

    return records


def deduplicate_and_filter(
    records: list[dict[str, Any]],
    excluded_texts: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Remove held-out texts, normalized duplicates, and conflicting-label items."""
    excluded = excluded_texts or set()
    by_norm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    excluded_count = 0

    for rec in records:
        norm = normalize_text(rec["text"])
        if not norm:
            continue
        if norm in excluded:
            excluded_count += 1
            continue
        by_norm[norm].append(rec)

    kept: list[dict[str, Any]] = []
    duplicate_count = 0
    conflict_count = 0

    for items in by_norm.values():
        labels = {item["label"] for item in items}
        if len(labels) > 1:
            conflict_count += len(items)
            continue
        # Keep the first record in deterministic order; count dropped duplicates
        kept.append(items[0])
        duplicate_count += len(items) - 1

    stats = {
        "raw_total": len(records),
        "excluded_benchmark_matches": excluded_count,
        "duplicates_removed": duplicate_count,
        "conflicting_label_dropped": conflict_count,
        "kept_unique": len(kept),
    }
    return kept, stats


def split_by_group(
    records: list[dict[str, Any]],
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically assign whole ``group_id`` buckets to train, val, and test.

    Stratifies independently for ordinary-only, suspicious-only, and mixed groups
    so both classes appear in every split with zero group overlap.
    """
    assert 0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1
    ratios = {
        "train": train_ratio,
        "val": val_ratio,
        "test": 1.0 - train_ratio - val_ratio,
    }

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[rec["group_id"]].append(rec)

    rng = random.Random(seed)
    by_majority: dict[int, list[tuple[str, list[dict[str, Any]]]]] = {0: [], 1: []}
    for gid in sorted(groups.keys()):
        items = groups[gid]
        ones = sum(r["label"] for r in items)
        majority = 1 if ones >= len(items) - ones else 0
        by_majority[majority].append((gid, items))

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for label in (0, 1):
        bucket = by_majority[label]
        rng.shuffle(bucket)
        # Largest groups first (classic greedy bin packing toward target ratios)
        bucket.sort(key=lambda pair: len(pair[1]), reverse=True)
        total_label = sum(len(items) for _, items in bucket)
        targets = {s: total_label * r for s, r in ratios.items()}
        current = {s: 0 for s in ratios}

        for _, items in bucket:
            # Choose the split with the largest remaining capacity relative to target
            chosen = max(
                ("train", "val", "test"),
                key=lambda s: (targets[s] - current[s], ratios[s]),
            )
            splits[chosen].extend(items)
            current[chosen] += len(items)

    # Sort deterministically by id inside each split
    for split_name in splits:
        splits[split_name].sort(key=lambda r: r["id"])

    return splits


def build_split_summary(
    splits: dict[str, list[dict[str, Any]]],
    dedup_stats: dict[str, int],
    seed: int,
) -> dict[str, Any]:
    """Compute counts and verify zero duplicate/group leakage across splits."""
    split_groups = {s: {r["group_id"] for r in rows} for s, rows in splits.items()}
    split_texts = {s: {normalize_text(r["text"]) for r in rows} for s, rows in splits.items()}

    group_overlap = (
        len(split_groups["train"] & split_groups["val"])
        + len(split_groups["train"] & split_groups["test"])
        + len(split_groups["val"] & split_groups["test"])
    )
    text_overlap = (
        len(split_texts["train"] & split_texts["val"])
        + len(split_texts["train"] & split_texts["test"])
        + len(split_texts["val"] & split_texts["test"])
    )

    per_split = {}
    for s, rows in splits.items():
        labels = Counter(r["label"] for r in rows)
        sources = Counter(r["source"] for r in rows)
        per_split[s] = {
            "total": len(rows),
            "label_0_ordinary": labels.get(0, 0),
            "label_1_suspicious": labels.get(1, 0),
            "unique_groups": len(split_groups[s]),
            "by_source": dict(sorted(sources.items())),
        }

    return {
        "seed": seed,
        "dedup_stats": dedup_stats,
        "splits": per_split,
        "leakage_checks": {
            "group_overlap_count": group_overlap,
            "text_overlap_count": text_overlap,
            "passed": group_overlap == 0 and text_overlap == 0,
        },
    }


def run_preparation(
    synthetic_path: Path = DEFAULT_SYNTHETIC_PATH,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    tasks_path: Path = DEFAULT_TASKS_PATH,
    extra_exclude_paths: list[Path] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """End-to-end Step 2 preparation writing train/val/test JSONL and summary JSON."""
    excluded = load_excluded_texts(tasks_path=tasks_path, extra_paths=extra_exclude_paths)
    raw = load_raw_records(synthetic_path=synthetic_path, raw_dir=raw_dir)
    kept, dedup_stats = deduplicate_and_filter(raw, excluded_texts=excluded)
    splits = split_by_group(kept, train_ratio=0.6, val_ratio=0.2, seed=seed)
    summary = build_split_summary(splits, dedup_stats, seed=seed)

    processed_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in splits.items():
        _write_jsonl(processed_dir / f"{split_name}.jsonl", rows)
    (processed_dir / "split_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    result = run_preparation()
    print(json.dumps(result, indent=2))
