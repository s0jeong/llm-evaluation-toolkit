"""OpenAI-compatible client for intervention and Base-Judge Completion."""

import asyncio
import json

import aiohttp

from .schemas import parse_sequence_labels, sequence_json_schema


def max_tokens_for(generation: dict, criterion: str, target_count: int) -> int:
    """Return the historical criterion- and request-size output-token cap."""
    if target_count < 1:
        raise ValueError("target_count must be positive")
    per_target = generation["per_target_max"]
    if criterion not in per_target:
        raise ValueError(f"Missing per-target token budget for {criterion}")
    multiplier = float(generation.get("token_headroom_multiplier", 1.4))
    fixed = int(generation.get("token_fixed_headroom", 400))
    return int(target_count * float(per_target[criterion]) * multiplier) + fixed


async def _request_structured(
    session: aiohttp.ClientSession,
    model: dict,
    generation: dict,
    messages: list[dict],
    schema: dict,
    *,
    criterion: str,
    target_count: int,
) -> tuple[dict, dict, str]:
    max_tokens = max_tokens_for(generation, criterion, target_count)
    payload = {
        "model": model["model"],
        "messages": messages,
        "temperature": generation["temperature"],
        "seed": generation["seed"],
        "max_tokens": max_tokens,
        "structured_outputs": {"json": schema},
    }
    timeout = aiohttp.ClientTimeout(total=generation["timeout_seconds"])
    max_retries = int(generation.get("max_retries", 2))
    backoff = float(generation.get("retry_backoff_seconds", 1.0))
    if max_retries < 0 or backoff < 0:
        raise ValueError("Retry settings must be nonnegative")

    errors = []
    for attempt in range(max_retries + 1):
        try:
            async with session.post(model["endpoint"], json=payload, timeout=timeout) as response:
                response.raise_for_status()
                body = await response.json()
            choice = body["choices"][0]
            if choice.get("finish_reason") != "stop":
                raise RuntimeError(
                    f"Incomplete structured generation: {choice.get('finish_reason')}"
                )
            raw_json = choice["message"]["content"]
            output = json.loads(raw_json)
            usage = dict(body.get("usage", {}))
            usage["request_attempts"] = attempt + 1
            return output, usage, raw_json
        except (
            aiohttp.ClientError,
            asyncio.TimeoutError,
            json.JSONDecodeError,
            KeyError,
            IndexError,
            TypeError,
            RuntimeError,
        ) as error:
            errors.append(f"{type(error).__name__}: {error}")
            if attempt == max_retries:
                break
            await asyncio.sleep(backoff * (2 ** attempt))
    raise RuntimeError(
        f"Structured request failed after {max_retries + 1} attempts: "
        + " | ".join(errors)
    )


async def request_intervention_judgment(
    session: aiohttp.ClientSession,
    model: dict,
    generation: dict,
    criterion: str,
    messages: list[dict],
    *,
    intervention_position: int,
) -> tuple[dict, dict, str]:
    """Evaluate one target at its actual slot and preserve verbatim JSON."""
    output, usage, raw_json = await _request_structured(
        session, model, generation, messages,
        sequence_json_schema(
            criterion, 1, slot_start=intervention_position
        ), criterion=criterion, target_count=1,
    )
    return (
        parse_sequence_labels(
            criterion, 1, output, slot_start=intervention_position
        )[0],
        usage,
        raw_json,
    )


async def request_sequence_judgments(
    session: aiohttp.ClientSession,
    model: dict,
    generation: dict,
    criterion: str,
    targets: list[dict],
    messages: list[dict],
    *,
    slot_start: int = 1,
) -> tuple[list[dict], dict]:
    """Call the Base Judge once for the exact remaining target slots."""
    schema = sequence_json_schema(criterion, len(targets), slot_start=slot_start)
    output, usage, _raw_json = await _request_structured(
        session, model, generation, messages, schema,
        criterion=criterion, target_count=len(targets),
    )
    return parse_sequence_labels(
        criterion, len(targets), output, slot_start=slot_start
    ), usage
