
"""Validate target JSONL against the Final Test population manifest."""

import argparse
import json
from collections import Counter
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    """Load evaluation targets from a JSONL file."""
    rows = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {exc}"
                ) from exc

            if not isinstance(row, dict):
                raise ValueError(
                    f"Line {line_number} must contain a JSON object."
                )

            rows.append(row)

    return rows


def validate_input(rows: list[dict], manifest: dict) -> dict:
    """Validate graph coverage, target IDs, and criterion counts."""

    requirements = manifest["input_validation_requirements"]
    population = manifest["expected_target_population"]

    expected_graphs = {
        int(value) for value in manifest["selected_sample_ids"]
    }
    expected_graph_count = int(requirements["expected_graph_count"])
    expected_target_count = int(requirements["expected_target_count"])

    expected_criterion_counts = {
        criterion: int(count)
        for criterion, count in population[
            "criterion_target_counts"
        ].items()
    }

    errors = []
    target_ids = []
    actual_graphs = set()
    criterion_counts = Counter()

    missing_target_ids = 0
    invalid_sample_ids = []
    invalid_criteria = []

    for line_number, row in enumerate(rows, start=1):
        # Validate target ID.
        target_id = row.get("target_id")

        if not isinstance(target_id, str) or not target_id.strip():
            missing_target_ids += 1
        else:
            target_ids.append(target_id)

        # Validate graph ID.
        sample_id = row.get("sample_id")

        try:
            if isinstance(sample_id, bool):
                raise ValueError

            graph_id = int(sample_id)

            if isinstance(sample_id, float) and not sample_id.is_integer():
                raise ValueError

            actual_graphs.add(graph_id)

        except (TypeError, ValueError, OverflowError):
            invalid_sample_ids.append(line_number)

        # Validate evaluation criterion.
        criterion = row.get("criterion")

        if (
            not isinstance(criterion, str)
            or criterion not in expected_criterion_counts
        ):
            invalid_criteria.append(line_number)
        else:
            criterion_counts[criterion] += 1

    # Validate duplicate target IDs.
    duplicates = sorted(
        target_id
        for target_id, count in Counter(target_ids).items()
        if count > 1
    )

    # Validate graph population.
    missing_graphs = sorted(expected_graphs - actual_graphs)
    unexpected_graphs = sorted(actual_graphs - expected_graphs)

    if len(expected_graphs) != expected_graph_count:
        errors.append("Manifest graph count is inconsistent.")

    if population["graph_count"] != expected_graph_count:
        errors.append("Expected graph counts in manifest do not match.")

    if population["total_targets"] != expected_target_count:
        errors.append("Expected target counts in manifest do not match.")

    if sum(expected_criterion_counts.values()) != expected_target_count:
        errors.append("Criterion target counts do not match the total.")

    if len(actual_graphs) != expected_graph_count:
        errors.append(
            f"Graph count mismatch: expected {expected_graph_count}, "
            f"found {len(actual_graphs)}."
        )

    if len(rows) != expected_target_count:
        errors.append(
            f"Target count mismatch: expected {expected_target_count}, "
            f"found {len(rows)}."
        )

    if missing_graphs and not requirements["missing_graph_ids_allowed"]:
        errors.append("Required graph IDs are missing.")

    if (
        unexpected_graphs
        and not requirements["unexpected_graph_ids_allowed"]
    ):
        errors.append("Unexpected graph IDs were found.")

    if missing_target_ids:
        errors.append("Missing or invalid target IDs were found.")

    if duplicates and not requirements["duplicate_target_ids_allowed"]:
        errors.append("Duplicate target IDs were found.")

    if invalid_sample_ids:
        errors.append("Invalid sample IDs were found.")

    if invalid_criteria:
        errors.append("Invalid evaluation criteria were found.")

    # Validate target count for each criterion.
    criterion_results = {}

    for criterion, expected_count in expected_criterion_counts.items():
        actual_count = criterion_counts.get(criterion, 0)

        criterion_results[criterion] = {
            "expected": expected_count,
            "actual": actual_count,
            "valid": actual_count == expected_count,
        }

        if actual_count != expected_count:
            errors.append(
                f"{criterion} count mismatch: "
                f"expected {expected_count}, found {actual_count}."
            )

    report = {
        "profile": manifest["profile_name"],
        "split": manifest["split_name"],
        "expected_graphs": expected_graph_count,
        "actual_graphs": len(actual_graphs),
        "expected_targets": expected_target_count,
        "actual_targets": len(rows),
        "criterion_target_counts": criterion_results,
        "missing_graphs": missing_graphs,
        "unexpected_graphs": unexpected_graphs,
        "missing_target_ids": missing_target_ids,
        "duplicate_target_ids": duplicates,
        "invalid_sample_id_lines": invalid_sample_ids,
        "invalid_criterion_lines": invalid_criteria,
        "valid": len(errors) == 0,
        "errors": errors,
    }

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate Final Test evaluation-target JSONL."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--provenance", required=True)
    args = parser.parse_args()

    try:
        manifest = json.loads(
            Path(args.provenance).read_text(encoding="utf-8")
        )
        rows = load_jsonl(Path(args.input))
        report = validate_input(rows, manifest)

    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Input validation error: {exc}\n")

    print(json.dumps(report, indent=2, ensure_ascii=False))

    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
