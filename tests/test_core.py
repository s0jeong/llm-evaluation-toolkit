"""Unit tests for the method-level behavior that does not require a model."""

import unittest

from evaluation.score import field_agreement, harmonic_mean
from llm_eval.schemas import LABELS
from llm_eval.data import ordered_sequences, receptive_batches
from llm_eval.prompts import build_intervention_messages
from llm_eval.run_evaluation import judgments_agree


EP = {
    "graph_presence": "PRESENCE_STRONG_MATCH",
    "graph_directionality": "DIRECTION_CORRECT",
    "graph_abstraction": "ABSTRACTION_ALIGNED",
    "text_presence": "PRESENCE_GRAPH_ONLY",
    "text_inference": "INFERENCE_DIRECT",
    "text_abstraction": "ABSTRACTION_ALIGNED",
}


class CoreBehaviorTest(unittest.TestCase):
    def test_all_required_fields_control_stopping(self) -> None:
        self.assertTrue(judgments_agree("edge_precision", EP, dict(EP)))
        changed = dict(EP, text_presence="PRESENCE_IMPLIED")
        self.assertFalse(judgments_agree("edge_precision", EP, changed))

    def test_field_level_agreement(self) -> None:
        for criterion, label_space in LABELS.items():
            with self.subTest(criterion=criterion):
                fields = list(label_space)
                total = len(fields)

                reference = {
                    field: choices[0]
                    for field, choices in label_space.items()
                }

                # All fields match.
                self.assertEqual(
                    field_agreement(criterion, reference, reference),
                    1.0,
                )

                # One field differs.
                partial = dict(reference)
                first_field = fields[0]
                partial[first_field] = label_space[first_field][1]

                self.assertAlmostEqual(
                    field_agreement(criterion, partial, reference),
                    (total - 1) / total,
                )

                # No fields match.
                different = {
                    field: choices[1]
                    for field, choices in label_space.items()
                }

                self.assertEqual(
                    field_agreement(criterion, different, reference),
                    0.0,
                )

    def test_receptive_batching_preserves_order(self) -> None:
        sequence = [{"position": index} for index in range(23)]
        batches = receptive_batches(sequence, 10)
        self.assertEqual([len(batch) for batch in batches], [10, 10, 3])
        self.assertEqual([row["position"] for batch in batches for row in batch], list(range(23)))

    def test_sequences_follow_adjacent_sample_and_criterion(self) -> None:
        rows = [
            {"sample_id": 1, "criterion": "node_precision"},
            {"sample_id": 1, "criterion": "node_precision"},
            {"sample_id": 1, "criterion": "edge_precision"},
        ]
        self.assertEqual([len(seq) for seq in ordered_sequences(rows)], [2, 1])

    def test_prompt_contains_only_accepted_history(self) -> None:
        target = {
            "criterion": "edge_precision",
            "target_id": "t2",
            "target": "A -> B",
            "source_text": "A affects B.",
            "reference_graph": {"nodes": ["A", "B"], "edges": [["A", "B"]]},
            "predicted_graph": {"nodes": ["A", "B"], "edges": [["A", "B"]]},
        }
        raw_json = '{  "TARGET_01_GRAPH_PRESENCE" : "PRESENCE_STRONG_MATCH"  }'
        user_prompt = build_intervention_messages(
            target, [raw_json], intervention_position=2
        )[1]["content"]
        self.assertIn(raw_json, user_prompt)
        self.assertIn("TARGET_ID=t2", user_prompt)
        self.assertIn("TARGET_02", user_prompt)

    def test_harmonic_mean(self) -> None:
        self.assertAlmostEqual(harmonic_mean(0.6, 0.4), 0.48)


if __name__ == "__main__":
    unittest.main()

