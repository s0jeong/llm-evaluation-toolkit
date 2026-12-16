"""Integration tests for the toolkit client using a local mock server."""

import json
import unittest

import aiohttp
from aiohttp import web

from llm_eval.client import request_intervention_judgment
from llm_eval.prompts import build_intervention_messages
from llm_eval.schemas import LABELS


class MockServerTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.attempts = 0

        async def handler(request: web.Request) -> web.Response:
            self.attempts += 1
            payload = await request.json()
            if self.attempts == 1:
                raise web.HTTPServiceUnavailable(text="retry once")
            properties = payload["structured_outputs"]["json"]["properties"]
            output = {name: spec["enum"][0] for name, spec in properties.items()}
            return web.json_response({
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": json.dumps(output)},
                }],
                "usage": {"completion_tokens": 7},
            })

        application = web.Application()
        application.router.add_post("/v1/chat/completions", handler)
        self.runner = web.AppRunner(application)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await self.site.start()
        socket = self.site._server.sockets[0]
        self.endpoint = f"http://127.0.0.1:{socket.getsockname()[1]}/v1/chat/completions"

    async def asyncTearDown(self) -> None:
        await self.runner.cleanup()

    async def test_retry_then_valid_structured_response(self) -> None:
        criterion = "node_recall"
        target = {
            "criterion": criterion,
            "sample_id": "mock",
            "target_id": "mock-nr-1",
            "target": "A",
            "reference_graph": {"nodes": ["A"], "edges": []},
            "predicted_graph": {"nodes": ["A"], "edges": []},
        }
        generation = {
            "temperature": 0,
            "seed": 0,
            "per_target_max": {
                "node_precision": 127.20, "node_recall": 78.20,
                "edge_precision": 118.20, "edge_recall": 77.20,
            },
            "token_headroom_multiplier": 1.4,
            "token_fixed_headroom": 400,
            "timeout_seconds": 5,
            "max_retries": 1,
            "retry_backoff_seconds": 0,
        }
        async with aiohttp.ClientSession() as session:
            labels, usage, raw_json = await request_intervention_judgment(
                session,
                {"model": "mock", "endpoint": self.endpoint},
                generation,
                criterion,
                build_intervention_messages(
                    target, [], intervention_position=2
                ),
                intervention_position=2,
            )
        self.assertEqual(set(labels), set(LABELS[criterion]))
        self.assertEqual(usage["request_attempts"], 2)
        self.assertEqual(len(json.loads(raw_json)), len(labels))
        self.assertEqual(self.attempts, 2)


if __name__ == "__main__":
    unittest.main()
