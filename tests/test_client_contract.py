
"""Offline tests for the chat payload/JSON contract of the supplied prompts."""

import json
import unittest

from llm_eval.client import max_tokens_for, request_intervention_judgment, request_sequence_judgments
from llm_eval.prompts import build_intervention_messages, build_sequence_messages
from llm_eval.schemas import LABELS


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def raise_for_status(self):
        return None

    async def json(self):
        values = {
            field: value["enum"][0]
            for field, value in self.payload["structured_outputs"]["json"]["properties"].items()
        }
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(values)}}],
            "usage": {"completion_tokens": 42},
        }


class FakeSession:
    def __init__(self):
        self.calls = []

    def post(self, endpoint, *, json, timeout):
        self.calls.append((endpoint, json))
        return FakeResponse(json)


def target(criterion):
    return {
        "criterion": criterion,
        "sample_id": "synthetic",
        "target_id": "id",
        "target": "A -> B",
        "reference_graph": {"nodes": ["A", "B"], "edges": [["A", "B"]]},
        "predicted_graph": {"nodes": ["A", "B"], "edges": [["A", "B"]]},
        "source_text": "A leads to B.",
    }


class ClientContractTest(unittest.IsolatedAsyncioTestCase):
    async def test_intervention_and_completion_payloads_all_criteria(self):
        for criterion in LABELS:
            with self.subTest(criterion=criterion):
                session = FakeSession()
                model = {
                    "model": "synthetic-judge",
                    "endpoint": "http://example.invalid/v1/chat/completions",
                }
                generation = {
                    "temperature": 0,
                    "seed": 0,
                    "timeout_seconds": 10,
                    "per_target_max": {
                        "node_precision": 127.20,
                        "node_recall": 78.20,
                        "edge_precision": 118.20,
                        "edge_recall": 77.20,
                    },
                    "token_headroom_multiplier": 1.4,
                    "token_fixed_headroom": 400,
                    "max_retries": 0,
                }

                t = target(criterion)

                for position in (1, 2, 3):
                    intervention_labels, _, raw_json = await request_intervention_judgment(
                        session,
                        model,
                        generation,
                        criterion,
                        build_intervention_messages(
                            t, [], intervention_position=position
                        ),
                        intervention_position=position,
                    )

                    payload = session.calls[position - 1][1]
                    expected = {
                        f"TARGET_{position:02d}_{field.upper()}"
                        for field in LABELS[criterion]
                    }

                    self.assertEqual(
                        set(intervention_labels),
                        set(LABELS[criterion]),
                    )
                    self.assertEqual(set(json.loads(raw_json)), expected)
                    self.assertEqual(
                        set(payload["structured_outputs"]["json"]["properties"]),
                        expected,
                    )
                    self.assertEqual(
                        payload["max_tokens"],
                        max_tokens_for(generation, criterion, 1),
                    )

                chunk = [dict(t, target_id=f"id-{i}") for i in range(2, 11)]
                outputs, usage = await request_sequence_judgments(
                    session,
                    model,
                    generation,
                    criterion,
                    chunk,
                    build_sequence_messages(chunk, [], slot_start=2),
                    slot_start=2,
                )

                self.assertEqual(len(outputs), 9)
                self.assertEqual(usage["completion_tokens"], 42)
                self.assertEqual(usage["request_attempts"], 1)
                self.assertEqual(
                    session.calls[3][1]["max_tokens"],
                    max_tokens_for(generation, criterion, 9),
                )

                keys = set(
                    session.calls[3][1]["structured_outputs"]["json"]["properties"]
                )
                self.assertEqual(len(keys), 9 * len(LABELS[criterion]))
                self.assertNotIn(
                    f'TARGET_01_{next(iter(LABELS[criterion])).upper()}',
                    keys,
                )
                self.assertIn(
                    f'TARGET_10_{next(iter(LABELS[criterion])).upper()}',
                    keys,
                )


if __name__ == "__main__":
    unittest.main()
