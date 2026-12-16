"""Multi-judge inference with intervention followed by Base-Judge Completion."""

import argparse
import asyncio
from pathlib import Path

import aiohttp

from .client import request_intervention_judgment, request_sequence_judgments
from .data import (
    append_jsonl,
    index_target_records,
    ordered_sequences,
    read_jsonl,
    read_yaml,
    receptive_batches,
)
from .prompts import build_intervention_messages, build_sequence_messages
from .schemas import required_fields


def judgments_agree(criterion: str, base: dict, strong: dict) -> bool:
    """Return true only when all required categorical fields match."""
    return all(base[field] == strong[field] for field in required_fields(criterion))


async def run(args: argparse.Namespace) -> None:
    """Evaluate ordered sequences and persist one record per target.

    Every receptive batch starts with empty judgment history. Early targets
    use independent single-target Base/Strong calls at their actual batch
    positions and append the accepted Strong
    Judge's verbatim JSON response. After Adaptive Early Stopping, one packed
    Base request produces the complete ordered remainder of the batch.
    """
    config = read_yaml(args.config)
    rows = read_jsonl(args.input)
    input_by_id = index_target_records(rows, "input")
    batch_size = config["method"]["receptive_batch_size"]
    max_strong_calls = config["method"]["max_strong_calls"]
    agreement_mode = config["method"].get(
        "judgment_agreement", "all_required_fields_exact"
    )
    if agreement_mode != "all_required_fields_exact":
        raise ValueError("Only all_required_fields_exact agreement is supported")
    if not (1 <= max_strong_calls <= batch_size <= 10):
        raise ValueError("Expected 1 <= K <= B <= 10 for the toolkit")
    output_path = Path(args.output)
    existing_rows = read_jsonl(args.output) if output_path.exists() else []
    existing_by_id = index_target_records(existing_rows, "output checkpoint")
    unexpected = sorted(set(existing_by_id) - set(input_by_id))
    if unexpected:
        raise ValueError(f"Output checkpoint contains unknown targets: {unexpected}")
    global_batch_index = 0

    async with aiohttp.ClientSession() as session:
        for sequence_index, sequence in enumerate(ordered_sequences(rows)):
            for batch_in_sequence, batch in enumerate(receptive_batches(sequence, batch_size)):
                batch_ids = [target["target_id"] for target in batch]
                completed = [target_id for target_id in batch_ids if target_id in existing_by_id]
                if completed:
                    if len(completed) != len(batch_ids):
                        raise ValueError(
                            "Cannot resume a partially committed receptive batch: "
                            f"batch_index={global_batch_index}, completed={completed}"
                        )
                    for target in batch:
                        old = existing_by_id[target["target_id"]]
                        if old.get("criterion") != target["criterion"]:
                            raise ValueError(
                                f"Checkpoint criterion mismatch for {target['target_id']}"
                            )
                    global_batch_index += 1
                    continue

                # History contains only accepted raw judgment JSON. Target and
                # batch metadata are persisted separately in batch_records.
                history: list[str] = []
                batch_records = []
                criterion = batch[0]["criterion"]
                intervention_count = 0

                # Phase 1: one separate K1 request to *each* judge per
                # early target; accept the Strong Judge's judgment.
                for batch_position, target in enumerate(
                    batch[:max_strong_calls], start=1
                ):
                    messages = build_intervention_messages(
                        target,
                        history,
                        intervention_position=batch_position,
                    )
                    base_result, strong_result = await asyncio.gather(
                        request_intervention_judgment(
                            session, config["base"], config["generation"],
                            criterion, messages,
                            intervention_position=batch_position,
                        ),
                        request_intervention_judgment(
                            session, config["strong"], config["generation"],
                            criterion, messages,
                            intervention_position=batch_position,
                        ),
                    )
                    base_labels, base_usage, base_raw_json = base_result
                    strong_labels, strong_usage, strong_raw_json = strong_result
                    judgment_agreement = judgments_agree(
                        criterion, base_labels, strong_labels
                    )
                    intervention_count += 1
                    batch_records.append({
                        "sample_id": target["sample_id"],
                        "criterion": criterion,
                        "target_id": target["target_id"],
                        "sequence_index": sequence_index,
                        "batch_index": global_batch_index,
                        "batch_in_sequence": batch_in_sequence,
                        "batch_position": batch_position,
                        "intervention_position": batch_position,
                        "output_slot": f"TARGET_{batch_position:02d}",
                        "history_count_before": len(history),
                        "request_mode": "intervention_k1",
                        "strong_called": True,
                        "base_labels": base_labels,
                        "strong_labels": strong_labels,
                        "judgment_agreement": judgment_agreement,
                        "early_stopped": judgment_agreement,
                        "accepted_judge": "strong",
                        "labels": strong_labels,
                        "base_raw_json": base_raw_json,
                        "strong_raw_json": strong_raw_json,
                        "base_usage": base_usage,
                        "strong_usage": strong_usage,
                    })
                    history.append(strong_raw_json)
                    if judgment_agreement:
                        break

                # Phase 2: after the first agreement OR K calls, evaluate
                # every remaining target in a *single* Base completion.
                remaining = batch[intervention_count:]
                if remaining:
                    slot_start = intervention_count + 1
                    packed_messages = build_sequence_messages(
                        remaining, history, slot_start=slot_start,
                    )
                    tail_labels, packed_usage = await request_sequence_judgments(
                        session, config["base"], config["generation"],
                        criterion, remaining, packed_messages,
                        slot_start=slot_start,
                    )
                    if len(tail_labels) != len(remaining):
                        raise RuntimeError("Packed tail output length mismatch")

                    # One model call generates the entire tail. Its usage is
                    # attached once, not repeated for each returned target.
                    for offset, (target, labels) in enumerate(zip(remaining, tail_labels)):
                        batch_position = slot_start + offset
                        batch_records.append({
                            "sample_id": target["sample_id"],
                            "criterion": criterion,
                            "target_id": target["target_id"],
                            "sequence_index": sequence_index,
                            "batch_index": global_batch_index,
                            "batch_in_sequence": batch_in_sequence,
                            "batch_position": batch_position,
                            "history_count_before": len(history),
                            "request_mode": "base_judge_completion",
                            "strong_called": False,
                            "base_labels": labels,
                            "strong_labels": None,
                            "judgment_agreement": None,
                            "early_stopped": None,
                            "accepted_judge": "base",
                            "labels": labels,
                            "base_usage": packed_usage if offset == 0 else {},
                            "strong_usage": None,
                        })
                if len(batch_records) != len(batch):
                    raise RuntimeError(
                        f"Incomplete batch output: expected={len(batch)}, got={len(batch_records)}"
                    )
                if len({record["target_id"] for record in batch_records}) != len(batch_records):
                    raise RuntimeError("Duplicate target_id generated inside receptive batch")
                append_jsonl(args.output, batch_records)
                existing_by_id.update({record["target_id"]: record for record in batch_records})
                global_batch_index += 1

    missing = sorted(set(input_by_id) - set(existing_by_id))
    if missing:
        raise RuntimeError(f"Inference completed with missing targets: {missing}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
