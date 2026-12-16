"""Criterion-specific categorical schemas used by the structured Judge."""

LABELS = {
    "node_precision": {
        "graph_presence": ["PRESENCE_STRONG_MATCH", "PRESENCE_WEAK_MATCH", "PRESENCE_NO_MATCH"],
        "graph_semantic": ["SEMANTIC_STRONG", "SEMANTIC_MODERATE", "SEMANTIC_WEAK", "SEMANTIC_NA"],
        "graph_abstraction": ["ABSTRACTION_BROADER", "ABSTRACTION_ALIGNED", "ABSTRACTION_NARROWER", "ABSTRACTION_NA"],
        "text_presence": ["PRESENCE_STRONG_MATCH", "PRESENCE_WEAK_MATCH", "PRESENCE_NO_MATCH"],
        "text_semantic": ["SEMANTIC_STRONG", "SEMANTIC_MODERATE", "SEMANTIC_WEAK", "SEMANTIC_NA"],
        "text_abstraction": ["ABSTRACTION_BROADER", "ABSTRACTION_ALIGNED", "ABSTRACTION_NARROWER", "ABSTRACTION_NA"],
    },
    "node_recall": {
        "importance": ["IMPORTANCE_CORE", "IMPORTANCE_INTERMEDIATE", "IMPORTANCE_PERIPHERAL"],
        "presence": ["PRESENCE_STRONG_MATCH", "PRESENCE_WEAK_MATCH", "PRESENCE_NO_MATCH"],
        "semantic": ["SEMANTIC_COMPLETE", "SEMANTIC_PARTIAL", "SEMANTIC_MINIMAL", "SEMANTIC_NA"],
        "abstraction": ["ABSTRACTION_BROADER", "ABSTRACTION_ALIGNED", "ABSTRACTION_NARROWER", "ABSTRACTION_NA"],
    },
    "edge_precision": {
        "graph_presence": ["PRESENCE_STRONG_MATCH", "PRESENCE_WEAK_MATCH", "PRESENCE_NO_MATCH"],
        "graph_directionality": ["DIRECTION_CORRECT", "DIRECTION_REVERSED", "DIRECTION_NA"],
        "graph_abstraction": ["ABSTRACTION_ALIGNED", "ABSTRACTION_BROADER", "ABSTRACTION_NARROWER", "ABSTRACTION_NA"],
        "text_presence": ["PRESENCE_GRAPH_ONLY", "PRESENCE_EXPLICIT", "PRESENCE_IMPLIED", "PRESENCE_NO_MATCH"],
        "text_inference": ["INFERENCE_DIRECT", "INFERENCE_DERIVED", "INFERENCE_STRETCHED", "INFERENCE_NA"],
        "text_abstraction": ["ABSTRACTION_ALIGNED", "ABSTRACTION_BROADER", "ABSTRACTION_NARROWER", "ABSTRACTION_NA"],
    },
    "edge_recall": {
        "importance": ["IMPORTANCE_CENTRAL", "IMPORTANCE_CONNECTING", "IMPORTANCE_AUXILIARY"],
        "presence": ["PRESENCE_STRONG_MATCH", "PRESENCE_WEAK_MATCH", "PRESENCE_NO_MATCH"],
        "directionality": ["DIRECTION_CORRECT", "DIRECTION_REVERSED", "DIRECTION_UNCLEAR", "DIRECTION_MISSING"],
        "abstraction": ["ABSTRACTION_ALIGNED", "ABSTRACTION_BROADER", "ABSTRACTION_NARROWER", "ABSTRACTION_NA"],
    },
}


def required_fields(criterion: str) -> list[str]:
    """Return the required fields in canonical order."""
    if criterion not in LABELS:
        raise ValueError(f"Unknown criterion: {criterion}")
    return list(LABELS[criterion])


def json_schema(criterion: str) -> dict:
    """Return a strict JSON schema for one target-level judgment."""
    properties = {
        name: {"type": "string", "enum": values}
        for name, values in LABELS[criterion].items()
    }
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def validate_labels(criterion: str, labels: dict) -> None:
    """Reject invalid fields, labels, and prompt-defined dependencies."""
    expected = set(required_fields(criterion))
    if set(labels) != expected:
        raise ValueError(f"Expected {sorted(expected)}, received {sorted(labels)}")
    for field, choices in LABELS[criterion].items():
        if labels[field] not in choices:
            raise ValueError(f"Invalid label for {criterion}.{field}: {labels[field]!r}")
    validate_dependencies(criterion, labels)


def validate_dependencies(criterion: str, labels: dict) -> None:
    """Validate only categorical dependencies explicitly stated in prompts.

    This function never repairs labels. It raises ``ValueError`` when a
    Presence=NO_MATCH decision is paired with a dependent non-NA label. The
    Edge-Precision GRAPH_ONLY label does not trigger NA: its prompt permits
    DIRECT/DERIVED/STRETCHED inference and ordinary abstraction labels.
    """
    errors = []

    def require(field: str, expected: str, reason: str) -> None:
        if labels[field] != expected:
            errors.append(f"{field} must be {expected} when {reason}")

    if criterion == "node_precision":
        if labels["graph_presence"] == "PRESENCE_NO_MATCH":
            require("graph_semantic", "SEMANTIC_NA", "graph_presence is PRESENCE_NO_MATCH")
            require("graph_abstraction", "ABSTRACTION_NA", "graph_presence is PRESENCE_NO_MATCH")
        if labels["text_presence"] == "PRESENCE_NO_MATCH":
            require("text_semantic", "SEMANTIC_NA", "text_presence is PRESENCE_NO_MATCH")
            require("text_abstraction", "ABSTRACTION_NA", "text_presence is PRESENCE_NO_MATCH")
    elif criterion == "node_recall":
        if labels["presence"] == "PRESENCE_NO_MATCH":
            require("semantic", "SEMANTIC_NA", "presence is PRESENCE_NO_MATCH")
            require("abstraction", "ABSTRACTION_NA", "presence is PRESENCE_NO_MATCH")
    elif criterion == "edge_precision":
        if labels["graph_presence"] == "PRESENCE_NO_MATCH":
            require("graph_directionality", "DIRECTION_NA", "graph_presence is PRESENCE_NO_MATCH")
            require("graph_abstraction", "ABSTRACTION_NA", "graph_presence is PRESENCE_NO_MATCH")
        if labels["text_presence"] == "PRESENCE_NO_MATCH":
            require("text_inference", "INFERENCE_NA", "text_presence is PRESENCE_NO_MATCH")
            require("text_abstraction", "ABSTRACTION_NA", "text_presence is PRESENCE_NO_MATCH")
    elif criterion == "edge_recall":
        if labels["presence"] == "PRESENCE_NO_MATCH":
            require("directionality", "DIRECTION_MISSING", "presence is PRESENCE_NO_MATCH")
            require("abstraction", "ABSTRACTION_NA", "presence is PRESENCE_NO_MATCH")
    else:
        raise ValueError(f"Unknown criterion: {criterion}")

    if errors:
        raise ValueError(f"Invalid dependencies for {criterion}: " + "; ".join(errors))


def sequence_json_schema(
    criterion: str, target_count: int, *, slot_start: int = 1
) -> dict:
    """Strict flat TARGET_XX_FIELD schema for a contiguous group of targets."""
    if criterion not in LABELS:
        raise ValueError(f"Unknown criterion: {criterion}")
    if not (1 <= slot_start and 1 <= target_count and slot_start + target_count <= 11):
        raise ValueError("Target slots must be within TARGET_01..TARGET_10")
    properties = {
        f"TARGET_{index:02d}_{field.upper()}": {"type": "string", "enum": choices}
        for index in range(slot_start, slot_start + target_count)
        for field, choices in LABELS[criterion].items()
    }
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def parse_sequence_labels(
    criterion: str,
    target_count: int,
    output: dict,
    *,
    slot_start: int = 1,
) -> list[dict]:
    """Parse flat TARGET_XX_FIELD outputs into canonical lowercase field dicts."""
    expected = set(
        sequence_json_schema(criterion, target_count, slot_start=slot_start)["properties"]
    )
    if not isinstance(output, dict) or set(output) != expected:
        raise ValueError("Invalid multi-target output fields")
    result = []
    for index in range(slot_start, slot_start + target_count):
        labels = {
            field: output[f"TARGET_{index:02d}_{field.upper()}"]
            for field in required_fields(criterion)
        }
        validate_labels(criterion, labels)
        result.append(labels)
    return result
