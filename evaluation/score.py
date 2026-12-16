"""Compute field-level categorical agreement, Node/Edge F1, quality, and optional QNRE."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from llm_eval.data import read_jsonl
from llm_eval.schemas import required_fields, validate_labels


def harmonic_mean(a: float, b: float) -> float:
    return 0.0 if a + b == 0 else 2.0 * a * b / (a + b)


def field_agreement(criterion: str, prediction: dict, annotation: dict) -> float:
    validate_labels(criterion, prediction)
    validate_labels(criterion, annotation)

    fields = required_fields(criterion)
    matched = sum(
        prediction[field] == annotation[field]
        for field in fields
    )
    return matched / len(fields)


def index_unique(rows: list[dict], source: str) -> dict[str, dict]:
    """Index records by target_id and reject missing or duplicate identifiers."""
    indexed = {}
    duplicates = []
    for line_number, row in enumerate(rows, 1):
        target_id = row.get("target_id")
        if not isinstance(target_id, str) or not target_id:
            raise ValueError(f"{source} line {line_number} has no nonempty target_id")
        if target_id in indexed:
            duplicates.append(target_id)
        else:
            indexed[target_id] = row
    if duplicates:
        raise ValueError(f"Duplicate target_id values in {source}: {sorted(set(duplicates))}")
    return indexed


def validate_coverage(
    predictions: dict[str, dict],
    annotations: dict[str, dict],
    expected_targets: int | None,
) -> None:
    """Require exact prediction/reference coverage and optional expected count."""
    prediction_ids = set(predictions)
    annotation_ids = set(annotations)
    missing_predictions = sorted(annotation_ids - prediction_ids)
    missing_annotations = sorted(prediction_ids - annotation_ids)
    if missing_predictions or missing_annotations:
        raise ValueError(
            "Target coverage mismatch: "
            f"missing_predictions={missing_predictions}, "
            f"missing_annotations={missing_annotations}"
        )
    if expected_targets is not None:
        if expected_targets < 0:
            raise ValueError("--expected-targets must be nonnegative")
        if len(predictions) != expected_targets or len(annotations) != expected_targets:
            raise ValueError(
                "Expected target count mismatch: "
                f"expected={expected_targets}, predictions={len(predictions)}, "
                f"annotations={len(annotations)}"
            )


def validate_pair(target_id: str, prediction: dict, annotation: dict) -> str:
    """Validate criterion identity and return the shared criterion."""
    prediction_criterion = prediction.get("criterion")
    annotation_criterion = annotation.get("criterion")
    if prediction_criterion != annotation_criterion:
        raise ValueError(
            f"Criterion mismatch for {target_id}: "
            f"prediction={prediction_criterion!r}, annotation={annotation_criterion!r}"
        )
    if prediction_criterion not in required_criteria():
        raise ValueError(f"Unknown criterion for {target_id}: {prediction_criterion!r}")
    return prediction_criterion


def required_criteria() -> set[str]:
    """Return criteria supported by the scorer."""
    return {"node_precision", "node_recall", "edge_precision", "edge_recall"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resources", help="Optional JSON with method and strong time/memory")
    parser.add_argument(
        "--expected-targets",
        type=int,
        help="Require this many unique predictions and reference-label records",
    )
    args = parser.parse_args()

    predictions = index_unique(read_jsonl(args.predictions), "predictions")
    annotations = index_unique(read_jsonl(args.annotations), "annotations")
    validate_coverage(predictions, annotations, args.expected_targets)
    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    target_scores = []

    for target_id, row in predictions.items():
        criterion = validate_pair(target_id, row, annotations[target_id])
        score = field_agreement(criterion, row["labels"], annotations[target_id]["labels"])
        totals[criterion] += score
        counts[criterion] += 1
        target_scores.append({"target_id": target_id, "criterion": criterion, "score": score})

    criteria = {name: totals[name] / counts[name] for name in sorted(counts)}
    required = required_criteria()
    result = {
        "metric": "field_level_categorical_agreement",
        "criteria": criteria,
        "counts": dict(counts),
        "targets": target_scores,
        "validation": {
            "unique_predictions": len(predictions),
            "unique_annotations": len(annotations),
            "coverage_exact": True,
            "expected_targets": args.expected_targets,
        },
    }
    if required.issubset(criteria):
        node_f1 = harmonic_mean(criteria["node_precision"], criteria["node_recall"])
        edge_f1 = harmonic_mean(criteria["edge_precision"], criteria["edge_recall"])
        quality = math.sqrt(node_f1 * edge_f1)
        result.update({"node_f1": node_f1, "edge_f1": edge_f1, "quality": quality})

        if args.resources:
            resources = json.loads(Path(args.resources).read_text(encoding="utf-8"))
            qnre = (quality / resources["strong_quality"]) * math.sqrt(
                (resources["strong_seconds_per_target"] / resources["seconds_per_target"])
                * (resources["strong_memory_gib"] / resources["memory_gib"])
            )
            result["qnre"] = qnre

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

