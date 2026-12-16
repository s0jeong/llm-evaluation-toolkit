"""Offline tests of Strong-Judge Intervention and Base-Judge Completion."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from evaluation.score import field_agreement
from llm_eval.prompts import (
    PROMPT_DIR, build_intervention_messages, build_sequence_messages,
    evaluation_prompt,
)
from llm_eval.run_evaluation import judgments_agree, run
from llm_eval.schemas import LABELS, parse_sequence_labels, sequence_json_schema, validate_labels


CRITERIA = tuple(LABELS)


def make_labels(criterion: str) -> dict:
    return {key: values[0] for key, values in LABELS[criterion].items()}


def alternate_labels(criterion: str) -> dict:
    labels = make_labels(criterion)
    first = next(iter(labels))
    labels[first] = LABELS[criterion][first][1]
    return labels


def make_targets(criterion: str, n: int, *, sample: str = "synthetic") -> list[dict]:
    graph = {"nodes": ["A", "B"], "edges": [["A", "B"]]}
    return [{
        "sample_id": sample,
        "criterion": criterion,
        "target_id": f"{sample}-{criterion}-{i:02d}",
        "target": f"Target {i}",
        "source_text": "A leads to B.",
        "reference_graph": graph,
        "predicted_graph": graph,
        "position": i,
    } for i in range(1, n + 1)]


class SchemaAndPromptTests(unittest.TestCase):
    def test_intervention_and_completion_schemas_for_every_criterion(self):
        for criterion in CRITERIA:
            with self.subTest(criterion=criterion):
                for start, count in ((1, 1), (1, 10), (2, 9), (3, 8), (4, 7), (10, 1)):
                    schema = sequence_json_schema(criterion, count, slot_start=start)
                    flat = {
                        field: choices[0]
                        for field, value in schema["properties"].items()
                        for choices in [value["enum"]]
                    }
                    decoded = parse_sequence_labels(criterion, count, flat, slot_start=start)
                    self.assertEqual(decoded, [make_labels(criterion)] * count)
                    if count > 1 or start != 1:
                        prompt = evaluation_prompt(criterion, start, count)
                        self.assertIn(f"TARGET_{start:02d}", prompt)
                        self.assertIn(f"TARGET_{start + count - 1:02d}", prompt)
                        self.assertNotIn("exactly ten requested", prompt) if count < 10 else None
                        for slot in range(1, 11):
                            token = f'"TARGET_{slot:02d}_{next(iter(LABELS[criterion])).upper()}"'
                            self.assertEqual(token in prompt, start <= slot < start + count)

    def test_intervention_and_completion_share_one_criterion_template(self):
        for criterion in CRITERIA:
            with self.subTest(criterion=criterion):
                intervention = evaluation_prompt(criterion, 1, 1)
                completion = evaluation_prompt(criterion, 1, 10)
                self.assertIn("TARGET_01", intervention)
                self.assertNotIn('"TARGET_02_', intervention)
                self.assertIn('"TARGET_10_', completion)
                template = (PROMPT_DIR / f"{criterion}.md").read_text(encoding="utf-8")
                opening = template.splitlines()[0]
                self.assertIn(opening, intervention)
                self.assertIn(opening, completion)
                self.assertIn("When evaluating, follow these guidelines:", intervention)
                self.assertIn("When evaluating, follow these guidelines:", completion)

    def test_field_agreement_and_label_validation(self):
        for criterion in CRITERIA:
            with self.subTest(criterion=criterion):
                labels = make_labels(criterion)
                altered = alternate_labels(criterion)
                validate_labels(criterion, labels)
                validate_labels(criterion, altered)
                self.assertFalse(judgments_agree(criterion, labels, altered))
                self.assertTrue(judgments_agree(criterion, labels, labels))
                self.assertAlmostEqual(
                    field_agreement(criterion, labels, altered),
                    (len(labels) - 1) / len(labels)
                )
                with self.assertRaises(ValueError):
                    validate_labels(criterion, {**labels, "extra_field": "INVALID"})
                with self.assertRaises(ValueError):
                    validate_labels(criterion, {k: v for k, v in labels.items() if k != next(iter(labels))})

    def test_completion_messages_reference_exact_remaining_slots(self):
        for criterion in CRITERIA:
            targets = make_targets(criterion, 10)
            history = [{"target_id": targets[0]["target_id"], "labels": make_labels(criterion)}]
            intervention = build_intervention_messages(
                targets[0], [], intervention_position=1
            )
            self.assertIn("TARGET_01", intervention[0]["content"])
            self.assertIn("TARGET_01", intervention[1]["content"])
            completion = build_sequence_messages(targets[1:], history, slot_start=2)
            self.assertIn("TARGET_02", completion[1]["content"])
            self.assertIn("TARGET_10", completion[1]["content"])
            self.assertIn(targets[0]["target_id"], completion[1]["content"])
            self.assertNotIn('"TARGET_01_', completion[0]["content"])
            self.assertIn('"TARGET_02_', completion[0]["content"])


class EvaluationWorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, criterion: str, agree_at: int | None, n: int = 10):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            targets = make_targets(criterion, n)
            input_path = root / "targets.jsonl"
            output_path = root / "output.jsonl"
            input_path.write_text(
                "".join(json.dumps(t) + "\n" for t in targets), encoding="utf-8"
            )
            config = {
                "base": {"model": "base-model"},
                "strong": {"model": "strong-model"},
                "method": {"receptive_batch_size": 10, "max_strong_calls": 3},
                "generation": {
                    "per_target_max": {
                        "node_precision": 127.20, "node_recall": 78.20,
                        "edge_precision": 118.20, "edge_recall": 77.20,
                    }
                },
            }
            intervention_calls = []
            async def fake_intervention(
                session, model, generation, criterion_arg, messages, *,
                intervention_position,
            ):
                intervention_calls.append(
                    (model["model"], intervention_position, messages)
                )
                target_id = messages[1]["content"].split("TARGET_ID=")[1].split("\n")[0]
                position = int(target_id.rsplit("-", 1)[1])
                labels = (
                    make_labels(criterion_arg)
                    if model["model"] == "strong-model" or position == agree_at
                    else alternate_labels(criterion_arg)
                )
                raw_json = (
                    '{  "TARGET_' + f"{intervention_position:02d}" + '_ORIGIN" : "'
                    + model["model"] + ",position=" + str(position) + '"  }'
                )
                return labels, {"completion_tokens": 9}, raw_json

            completion_calls = []
            async def fake_completion(
                session, model, generation, criterion_arg, target_chunk, messages,
                *, slot_start=1,
            ):
                completion_calls.append((slot_start, list(target_chunk), messages))
                return [make_labels(criterion_arg) for _ in target_chunk], {"completion_tokens": 99}

            args = argparse.Namespace(
                config="unused.yaml", input=str(input_path), output=str(output_path)
            )
            with (
                patch("llm_eval.run_evaluation.read_yaml", return_value=config),
                patch(
                    "llm_eval.run_evaluation.request_intervention_judgment",
                    side_effect=fake_intervention,
                ) as mock_intervention,
                patch("llm_eval.run_evaluation.request_sequence_judgments", side_effect=fake_completion),
            ):
                await run(args)
            records = [json.loads(line) for line in output_path.read_text().splitlines()]
            expected_interventions = min(agree_at or 3, n)
            self.assertEqual(mock_intervention.call_count, 2 * expected_interventions)
            self.assertEqual(len(records), n)
            self.assertEqual([r["target_id"] for r in records], [t["target_id"] for t in targets])
            self.assertEqual(sum(r["strong_called"] for r in records), expected_interventions)
            self.assertTrue(all(r["accepted_judge"] == "strong" for r in records[:expected_interventions]))
            self.assertTrue(all(r["accepted_judge"] == "base" for r in records[expected_interventions:]))
            self.assertEqual(len(completion_calls), 1 if n > expected_interventions else 0)
            for position in range(1, expected_interventions + 1):
                calls = [
                    (model_name, messages)
                    for model_name, call_position, messages in intervention_calls
                    if call_position == position
                ]
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[0][1], calls[1][1])
                slot = f"TARGET_{position:02d}"
                self.assertIn(slot, calls[0][1][0]["content"])
                self.assertIn(slot, calls[0][1][1]["content"])
                self.assertIn(
                    f'"{slot}_{next(iter(LABELS[criterion])).upper()}"',
                    calls[0][1][0]["content"],
                )
            for position, record in enumerate(records[:expected_interventions], start=1):
                expected_raw = (
                    '{  "TARGET_' + f"{position:02d}" + '_ORIGIN" : '
                    '"strong-model,position=' + str(position) + '"  }'
                )
                self.assertEqual(record["strong_raw_json"], expected_raw)
                self.assertNotIn("target_id", record["strong_raw_json"])
                self.assertEqual(record["output_slot"], f"TARGET_{position:02d}")
                if position < expected_interventions:
                    next_target_id = targets[position]["target_id"]
                    next_prompts = [
                        messages[1]["content"]
                        for _model, _position, messages in intervention_calls
                        if f"TARGET_ID={next_target_id}" in messages[1]["content"]
                    ]
                    self.assertEqual(len(next_prompts), 2)
                    self.assertTrue(all(expected_raw in prompt for prompt in next_prompts))
            if completion_calls:
                start, chunk, messages = completion_calls[0]
                self.assertEqual(start, expected_interventions + 1)
                self.assertEqual(len(chunk), n - expected_interventions)
                self.assertEqual(records[expected_interventions]["base_usage"], {"completion_tokens": 99})
                self.assertTrue(all(r["base_usage"] == {} for r in records[expected_interventions + 1:]))
                expected_history_counts = list(range(expected_interventions)) + [
                    expected_interventions
                ] * (n - expected_interventions)
                self.assertEqual(
                    [r["history_count_before"] for r in records],
                    expected_history_counts,
                )
                self.assertIn(f"TARGET_{start:02d}", messages[1]["content"])
                for record in records[:expected_interventions]:
                    self.assertIn(record["strong_raw_json"], messages[1]["content"])
                    self.assertNotIn(record["base_raw_json"], messages[1]["content"])

    async def test_intervention_one_two_three_or_no_agreement(self):
        for criterion in CRITERIA:
            for agree_at in (1, 2, 3, None):
                with self.subTest(criterion=criterion, agree_at=agree_at):
                    await self.run_case(criterion, agree_at)

    async def test_no_completion_when_batch_shorter_than_intervention_limit(self):
        for criterion in CRITERIA:
            await self.run_case(criterion, agree_at=None, n=2)

    async def test_batch_boundary_history_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            targets = make_targets("node_recall", 12)
            input_path = root / "t.jsonl"
            output_path = root / "o.jsonl"
            input_path.write_text("".join(json.dumps(t) + "\n" for t in targets))
            config = {
                "base": {"model": "base"}, "strong": {"model": "strong"},
                "method": {"receptive_batch_size": 10, "max_strong_calls": 3},
                "generation": {
                    "per_target_max": {
                        "node_precision": 127.20, "node_recall": 78.20,
                        "edge_precision": 118.20, "edge_recall": 77.20,
                    }
                },
            }
            async def intervention(
                session, model, generation, criterion, messages, *,
                intervention_position,
            ):
                raw = (
                    '{"TARGET_' + f"{intervention_position:02d}"
                    + '_JUDGE":"' + model["model"] + '"}'
                )
                return make_labels(criterion), {}, raw
            async def completion(session, model, generation, criterion, targets, messages, *, slot_start):
                return [make_labels(criterion) for _ in targets], {}
            with (
                patch("llm_eval.run_evaluation.read_yaml", return_value=config),
                patch(
                    "llm_eval.run_evaluation.request_intervention_judgment",
                    side_effect=intervention,
                ) as intervention_mock,
                patch("llm_eval.run_evaluation.request_sequence_judgments", side_effect=completion) as completion_mock,
            ):
                await run(argparse.Namespace(config="unused", input=str(input_path), output=str(output_path)))
            records = [json.loads(line) for line in output_path.read_text().splitlines()]
            self.assertEqual(len(records), 12)
            self.assertEqual(intervention_mock.call_count, 4)  # 2 Judge calls per batch
            self.assertEqual(completion_mock.call_count, 2)
            self.assertEqual([records[i]["history_count_before"] for i in (0, 10)], [0, 0])
            self.assertEqual([r["batch_index"] for r in records], [0] * 10 + [1] * 2)

    async def test_completed_batches_resume_without_new_requests(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            targets = make_targets("node_recall", 10)
            input_path = root / "targets.jsonl"
            output_path = root / "output.jsonl"
            input_path.write_text(
                "".join(json.dumps(target) + "\n" for target in targets), encoding="utf-8"
            )
            config = {
                "base": {"model": "base"},
                "strong": {"model": "strong"},
                "method": {"receptive_batch_size": 10, "max_strong_calls": 3},
                "generation": {
                    "per_target_max": {
                        "node_precision": 127.20, "node_recall": 78.20,
                        "edge_precision": 118.20, "edge_recall": 77.20,
                    }
                },
            }

            async def intervention(
                session, model, generation, criterion, messages, *,
                intervention_position,
            ):
                raw = (
                    '{"TARGET_' + f"{intervention_position:02d}"
                    + '_JUDGE":"' + model["model"] + '"}'
                )
                return make_labels(criterion), {}, raw

            async def completion(session, model, generation, criterion, targets, messages, *, slot_start):
                return [make_labels(criterion) for _ in targets], {}

            args = argparse.Namespace(config="unused", input=str(input_path), output=str(output_path))
            with (
                patch("llm_eval.run_evaluation.read_yaml", return_value=config),
                patch(
                    "llm_eval.run_evaluation.request_intervention_judgment",
                    side_effect=intervention,
                ),
                patch("llm_eval.run_evaluation.request_sequence_judgments", side_effect=completion),
            ):
                await run(args)

            first = output_path.read_text(encoding="utf-8")
            with (
                patch("llm_eval.run_evaluation.read_yaml", return_value=config),
                patch(
                    "llm_eval.run_evaluation.request_intervention_judgment",
                    side_effect=AssertionError("unexpected request"),
                ),
                patch("llm_eval.run_evaluation.request_sequence_judgments", side_effect=AssertionError("unexpected request")),
            ):
                await run(args)
            self.assertEqual(output_path.read_text(encoding="utf-8"), first)


if __name__ == "__main__":
    unittest.main()
