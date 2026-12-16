"""Tests for prompt-defined categorical dependency validation."""

import unittest

from llm_eval.schemas import validate_dependencies, validate_labels


class DependencyValidationTest(unittest.TestCase):
    def test_node_no_match_requires_na(self) -> None:
        labels = {
            "importance": "IMPORTANCE_CORE",
            "presence": "PRESENCE_NO_MATCH",
            "semantic": "SEMANTIC_NA",
            "abstraction": "ABSTRACTION_NA",
        }
        validate_labels("node_recall", labels)
        with self.assertRaisesRegex(ValueError, "semantic must be SEMANTIC_NA"):
            validate_labels("node_recall", {**labels, "semantic": "SEMANTIC_COMPLETE"})

    def test_edge_recall_no_match_requires_missing_and_na(self) -> None:
        labels = {
            "importance": "IMPORTANCE_CENTRAL",
            "presence": "PRESENCE_NO_MATCH",
            "directionality": "DIRECTION_MISSING",
            "abstraction": "ABSTRACTION_NA",
        }
        validate_dependencies("edge_recall", labels)
        with self.assertRaisesRegex(ValueError, "directionality must be DIRECTION_MISSING"):
            validate_dependencies(
                "edge_recall", {**labels, "directionality": "DIRECTION_CORRECT"}
            )

    def test_edge_precision_graph_only_allows_non_na_text_fields(self) -> None:
        labels = {
            "graph_presence": "PRESENCE_STRONG_MATCH",
            "graph_directionality": "DIRECTION_CORRECT",
            "graph_abstraction": "ABSTRACTION_ALIGNED",
            "text_presence": "PRESENCE_GRAPH_ONLY",
            "text_inference": "INFERENCE_DIRECT",
            "text_abstraction": "ABSTRACTION_ALIGNED",
        }
        validate_labels("edge_precision", labels)

    def test_edge_precision_text_no_match_requires_na(self) -> None:
        labels = {
            "graph_presence": "PRESENCE_STRONG_MATCH",
            "graph_directionality": "DIRECTION_CORRECT",
            "graph_abstraction": "ABSTRACTION_ALIGNED",
            "text_presence": "PRESENCE_NO_MATCH",
            "text_inference": "INFERENCE_NA",
            "text_abstraction": "ABSTRACTION_NA",
        }
        validate_labels("edge_precision", labels)
        with self.assertRaisesRegex(ValueError, "text_inference must be INFERENCE_NA"):
            validate_labels(
                "edge_precision", {**labels, "text_inference": "INFERENCE_DIRECT"}
            )


if __name__ == "__main__":
    unittest.main()

