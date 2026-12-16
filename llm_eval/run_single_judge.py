"""Run a single Judge with continuous history over each evaluation sequence."""

import argparse
import asyncio
from pathlib import Path

import aiohttp

from .client import request_sequence_judgments
from .data import append_jsonl, index_target_records, ordered_sequences, read_jsonl, read_yaml
from .prompts import build_sequence_messages



async def run(args: argparse.Namespace) -> None:
    """Evaluate each ordered sequence with one configured Judge role.

    Requests contain at most ten targets because the supplied master prompts
    define TARGET_01 through TARGET_10. Accepted labels remain available to
    later continuation requests in the same sequence.
    """
    config = read_yaml(args.config)
    rows = read_jsonl(args.input)
    input_by_id = index_target_records(rows, "input")
    output_path = Path(args.output)
    existing_rows = read_jsonl(args.output) if output_path.exists() else []
    existing_by_id = index_target_records(existing_rows, "output checkpoint")
    unexpected = sorted(set(existing_by_id) - set(input_by_id))
    if unexpected:
        raise ValueError(f"Output checkpoint contains unknown targets: {unexpected}")

    async with aiohttp.ClientSession() as session:
        for sequence_index, sequence in enumerate(
            ordered_sequences(rows)
        ):
            if not sequence:
                continue

            criterion = sequence[0]["criterion"]
            history: list[dict] = []

            # Evaluate up to ten targets per packed request; retain history
            # over continuation calls without resetting at chunk boundaries.
            limit = args.max_targets_per_request

            if limit < 0:
                raise ValueError(
                    "max_targets_per_request must be nonnegative"
                )

            # Supplied multi-target prompts support up to ten slots.
            if limit > 10:
                raise ValueError("At most 10 targets per packed request")
            chunk_size = limit if limit > 0 else 10

            for start in range(0, len(sequence), chunk_size):
                chunk = sequence[start:start + chunk_size]
                chunk_ids = [target["target_id"] for target in chunk]
                completed = [target_id for target_id in chunk_ids if target_id in existing_by_id]
                if completed:
                    if len(completed) != len(chunk_ids):
                        raise ValueError(
                            "Cannot resume a partially committed packed request: "
                            f"sequence_index={sequence_index}, start={start}, completed={completed}"
                        )
                    for target in chunk:
                        old = existing_by_id[target["target_id"]]
                        if old.get("criterion") != criterion or old.get("accepted_judge") != args.role:
                            raise ValueError(
                                f"Checkpoint protocol mismatch for {target['target_id']}"
                            )
                        history.append({
                            "target_id": target["target_id"],
                            "target": target["target"],
                            "labels": old["labels"],
                        })
                    continue

                messages = build_sequence_messages(
                    chunk,
                    history,
                )

                judgments, usage = await request_sequence_judgments(
                    session,
                    config[args.role],
                    config["generation"],
                    criterion,
                    chunk,
                    messages,
                )

                if len(judgments) != len(chunk):
                    raise RuntimeError(
                        "Mismatch between targets and judgments"
                    )

                chunk_records = []
                for offset, (target, labels) in enumerate(
                    zip(chunk, judgments)
                ):
                    record = {
                        "sample_id": target["sample_id"],
                        "criterion": criterion,
                        "target_id": target["target_id"],
                        "sequence_index": sequence_index,
                        "sequence_position": start + offset + 1,
                        "history_count_before": len(history),
                        "accepted_judge": args.role,
                        "labels": labels,
                        "usage": usage if offset == 0 else {},
                    }

                    chunk_records.append(record)

                    history.append({
                        "target_id": target["target_id"],
                        "target": target["target"],
                        "labels": labels,
                    })
                if len({record["target_id"] for record in chunk_records}) != len(chunk_records):
                    raise RuntimeError("Duplicate target_id generated inside packed request")
                append_jsonl(args.output, chunk_records)
                existing_by_id.update({record["target_id"]: record for record in chunk_records})

    missing = sorted(set(input_by_id) - set(existing_by_id))
    if missing:
        raise RuntimeError(f"Inference completed with missing targets: {missing}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--role", choices=["base", "strong"], required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--max-targets-per-request",
        type=int,
        default=0,
        help="0: groups of up to 10; 1–10: custom target count per request",
    )

    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()

