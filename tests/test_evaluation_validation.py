"""Validate evaluation outputs and reference-label consistency."""

import unittest

from evaluation.score import index_unique, validate_coverage, validate_pair


def row(target_id: str, criterion: str = "node_recall") -> dict:
    return {"target_id": target_id, "criterion": criterion, "labels": {}}


class EvaluationValidationTest(unittest.TestCase):
    def test_duplicate_target_id_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Duplicate target_id"):
            index_unique([row("x"), row("x")], "predictions")

    def test_missing_prediction_or_annotation_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing_predictions"):
            validate_coverage({"a": row("a")}, {"a": row("a"), "b": row("b")}, None)
        with self.assertRaisesRegex(ValueError, "missing_annotations"):
            validate_coverage({"a": row("a"), "b": row("b")}, {"a": row("a")}, None)

    def test_expected_target_count_rejected(self) -> None:
        records = {"a": row("a")}
        with self.assertRaisesRegex(ValueError, "Expected target count mismatch"):
            validate_coverage(records, records, 2)

    def test_criterion_mismatch_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Criterion mismatch"):
            validate_pair("a", row("a", "node_recall"), row("a", "edge_recall"))


if __name__ == "__main__":
    unittest.main()

