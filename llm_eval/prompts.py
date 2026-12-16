"""Build K1 and multi-target messages from one template per criterion.

Each criterion has one canonical prompt containing its evaluation guidance,
categorical labels, dependency rules, and a ten-slot output illustration. The
builder adapts only the requested target range and JSON illustration. Both
intervention and Base-Judge Completion requests use the same criterion-specific
evaluation instructions and label definitions.
"""

import json
import re
from pathlib import Path

from .schemas import LABELS

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
_NUMBER_WORDS = (
    "zero", "one", "two", "three", "four", "five", "six",
    "seven", "eight", "nine", "ten",
)


def _single_target_grammar(text: str) -> str:
    """Make a one-target rendering grammatical without changing guidance."""
    replacements = {
        "one target nodes": "one target node",
        "one target edges": "one target edge",
        "one target ground-truth nodes": "one target ground-truth node",
        "one target ground-truth edges": "one target ground-truth edge",
        "one requested nodes": "one requested node",
        "one requested edges": "one requested edge",
        "one requested ground-truth nodes": "one requested ground-truth node",
        "one requested ground-truth edges": "one requested ground-truth edge",
        "assigned to fixed TARGET slots from TARGET_01":
            "assigned to the fixed TARGET slot TARGET_01",
        "in fixed slots named TARGET_01": "in the fixed slot named TARGET_01",
        "Output exactly one evaluations, one for each TARGET slot from TARGET_01":
            "Output exactly one evaluation, for TARGET_01",
    }
    for original, replacement in replacements.items():
        text = text.replace(original, replacement)
    return text


def intervention_system_prompt(criterion: str, intervention_position: int) -> str:
    """Build a one-target prompt at its actual receptive-batch position."""
    return evaluation_prompt(criterion, intervention_position, 1)


def evaluation_prompt(criterion: str, slot_start: int, count: int) -> str:
    """Adapt one criterion template to the exact requested target slots.

    The same file is used for a single intervention and any contiguous packed
    request up to K10. Evaluation guidance and label semantics are unchanged.
    """
    if criterion not in LABELS:
        raise ValueError(f"Unknown criterion: {criterion}")
    last_slot = slot_start + count - 1
    if not (1 <= slot_start <= last_slot <= 10):
        raise ValueError("Packed slots must be a nonempty subset of TARGET_01..TARGET_10")

    template = (PROMPT_DIR / f"{criterion}.md").read_text(encoding="utf-8")
    marker = "# Expected Output Format"
    if template.count(marker) != 1:
        raise ValueError(f"Missing or duplicate output-format marker: {criterion}")
    guidance, output_section = template.split(marker, 1)
    original_range = "TARGET_01 through TARGET_10"
    if original_range not in guidance:
        raise ValueError(f"Unexpected template target range for {criterion}")
    adapted_range = (
        f"TARGET_{slot_start:02d}"
        if count == 1
        else f"TARGET_{slot_start:02d} through TARGET_{last_slot:02d}"
    )
    guidance = guidance.replace(original_range, adapted_range)
    guidance = re.sub(r"\bten\b", _NUMBER_WORDS[count], guidance, flags=re.IGNORECASE)
    if count == 1:
        guidance = _single_target_grammar(guidance)

    # Preserve the output restrictions but replace the ten-slot JSON example
    # with an exact illustration for the requested contiguous slots.
    example_marker = "The JSON object must have exactly this structure:"
    if output_section.count(example_marker) != 1:
        raise ValueError(f"Unexpected output illustration for {criterion}")
    restrictions, original_example = output_section.split(example_marker, 1)
    restrictions = restrictions.replace(original_range, adapted_range)
    restrictions = re.sub(r"\bten\b", _NUMBER_WORDS[count], restrictions, flags=re.IGNORECASE)
    if count == 1:
        restrictions = _single_target_grammar(restrictions)

    # Reuse the model's original per-field placeholders from TARGET_01.
    placeholders = {}
    for field in LABELS[criterion]:
        regex = rf'"TARGET_01_{field.upper()}"\s*:\s*"([^"]+)"'
        match = re.search(regex, original_example)
        if not match:
            raise ValueError(f"Missing original JSON example for {criterion}.{field}")
        placeholders[field] = match.group(1)

    example = {
        f"TARGET_{index:02d}_{field.upper()}": placeholders[field]
        for index in range(slot_start, last_slot + 1)
        for field in LABELS[criterion]
    }
    return (
        guidance.rstrip() + "\n\n" + marker + restrictions
        + example_marker + "\n\n"
        + json.dumps(example, indent=2, ensure_ascii=False) + "\n"
    )


def packed_system_prompt(criterion: str, slot_start: int, count: int) -> str:
    """Compatibility wrapper for a multi-target canonical prompt."""
    return evaluation_prompt(criterion, slot_start, count)


def _history_text(accepted_history: list[str | dict]) -> str:
    if not accepted_history:
        return "EMPTY"
    # The toolkit intervention history stores verbatim model JSON strings. Dict input
    # remains supported for the single-Judge runner's parsed-label history.
    return "\n".join(
        item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
        for item in accepted_history
    )


def _shared_context(target: dict) -> list[str]:
    criterion = target["criterion"]
    sections = [f"# Evaluation criterion\n{criterion}"]
    if criterion in {"node_precision", "edge_precision"}:
        sections.append(f"# Original source text\n{target.get('source_text', '')}")
    sections.extend([
        "# Ground Truth Causal Graph\n"
        + json.dumps(target["reference_graph"], ensure_ascii=False),
        "# Generated Causal Graph\n"
        + json.dumps(target["predicted_graph"], ensure_ascii=False),
    ])
    return sections


def build_intervention_messages(
    target: dict,
    accepted_history: list[str],
    *,
    intervention_position: int,
) -> list[dict]:
    """Build a one-target intervention request using verbatim JSON history."""
    if not 1 <= intervention_position <= 10:
        raise ValueError("intervention_position must be within TARGET_01..TARGET_10")
    slot = f"TARGET_{intervention_position:02d}"
    sections = _shared_context(target)
    sections.extend([
        f"# Accepted judgment history\n{_history_text(accepted_history)}",
        "# TARGET LIST\n"
        + f"{slot}: {target['target']}\nTARGET_ID={target['target_id']}\n"
        + f"TARGET={target['target']}",
    ])
    return [
        {
            "role": "system",
            "content": intervention_system_prompt(
                target["criterion"], intervention_position
            ),
        },
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def build_sequence_messages(
    targets: list[dict],
    accepted_history: list[str | dict],
    *,
    slot_start: int = 1,
) -> list[dict]:
    """One packed request for the requested contiguous batch slots."""
    if not targets:
        raise ValueError("Empty target sequence")
    first = targets[0]
    for target in targets:
        if target["criterion"] != first["criterion"]:
            raise ValueError("Mixed evaluation criteria in packed request")
        if target["sample_id"] != first["sample_id"]:
            raise ValueError("Mixed documents in packed request")
        for field in ("reference_graph", "predicted_graph"):
            if target[field] != first[field]:
                raise ValueError(f"Inconsistent shared {field} in packed request")
        if first["criterion"] in {"node_precision", "edge_precision"}:
            if target.get("source_text", "") != first.get("source_text", ""):
                raise ValueError("Inconsistent source text in packed request")

    system = evaluation_prompt(first["criterion"], slot_start, len(targets))
    sections = _shared_context(first)
    sections.append(f"# Accepted judgment history\n{_history_text(accepted_history)}")
    target_type = "EDGE" if first["criterion"].startswith("edge_") else "NODE"
    target_lines = []
    for index, target in enumerate(targets, start=slot_start):
        target_lines.append(
            f"TARGET_{index:02d}: {target['target']}\nTARGET_ID={target['target_id']}"
        )
    sections.append(f"# TARGET {target_type} LIST\n" + "\n\n".join(target_lines))
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(sections)},
    ]
