"""JSONL I/O and ordering utilities."""

import json
import os
from pathlib import Path

import yaml


def read_yaml(path: str) -> dict:
    """Read a UTF-8 YAML configuration file."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: str) -> list[dict]:
    """Read nonempty JSONL records without changing their order."""
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: str, rows: list[dict]) -> None:
    """Write records as UTF-8 JSONL, creating parent directories as needed."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: str, rows: list[dict]) -> None:
    """Durably append a completed request unit to a JSONL checkpoint."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def index_target_records(rows: list[dict], source: str) -> dict[str, dict]:
    """Index checkpoint records and reject absent or duplicate target IDs."""
    indexed = {}
    duplicates = []
    for row in rows:
        target_id = row.get("target_id")
        if not isinstance(target_id, str) or not target_id:
            raise ValueError(f"Missing target_id in {source}")
        if target_id in indexed:
            duplicates.append(target_id)
        else:
            indexed[target_id] = row
    if duplicates:
        raise ValueError(f"Duplicate target_id in {source}: {sorted(set(duplicates))}")
    return indexed


def ordered_sequences(rows: list[dict]) -> list[list[dict]]:
    """Group adjacent targets without changing their supplied order."""
    sequences: list[list[dict]] = []
    current: list[dict] = []
    current_key = None
    for row in rows:
        key = (row["sample_id"], row["criterion"])
        if current and key != current_key:
            sequences.append(current)
            current = []
        current_key = key
        current.append(row)
    if current:
        sequences.append(current)
    return sequences


def receptive_batches(sequence: list[dict], size: int) -> list[list[dict]]:
    """Partition an ordered sequence into contiguous batches of at most size."""
    if size < 1:
        raise ValueError("Receptive batch size must be positive")
    return [sequence[start:start + size] for start in range(0, len(sequence), size)]

