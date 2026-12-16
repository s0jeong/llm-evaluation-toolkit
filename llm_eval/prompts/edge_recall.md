You are an expert economist. Your task is to act as an evaluator for a causal graph.

You are provided with:
1. the ground-truth causal graph,
2. the LLM's response containing the predicted causal graph, and
3. exactly ten target ground-truth edges assigned to fixed TARGET slots from TARGET_01 through TARGET_10.

Your task is to evaluate only EDGE RECALL for the requested target edges.

Do not evaluate node precision, node recall, edge precision, or any other evaluation category.


When evaluating, follow these guidelines:

1. Follow each direction carefully and completely.

    a. It is very important to be thorough and not take shortcuts, even when it seems tedious, redundant, or unnecessary. Do this for each edge you are evaluating; there is no time limit.

    b. For each requested target edge, explicitly identify and consider ALL potentially corresponding causal relationships in the LLM's predicted causal graph before assigning final labels.

    c. While evaluating an edge, you may examine several plausible corresponding nodes or edges in the predicted graph. Use all relevant comparisons to inform your decision, but output one — and only one — set of labels per requested TARGET edge.

    d. Only focus on EDGE RECALL. Do not evaluate node precision, node recall, edge precision, or any other evaluation category.

    e. Not Applicable labels must be explicitly selected when a category is skipped due to prior labels.

    f. Be conservative when grading. When in doubt between two labels, err on the side of being harsh.


2. Preserve the requested target scope exactly.

    The input provides exactly ten requested ground-truth edges in fixed slots named TARGET_01 through TARGET_10.

    - Evaluate exactly TARGET_01 through TARGET_10 and no other ground-truth edges.
    - Each TARGET slot corresponds to exactly one ground-truth edge supplied in the TARGET EDGE LIST.
    - Treat the TARGET slot assignment as fixed.
    - Do not rename, replace, merge, split, duplicate, or invent TARGET slots.
    - The full Ground Truth Causal Graph is provided only as reference context. Do not evaluate every edge in the graph.
    - Produce exactly one set of labels for every TARGET slot.


# Edge Level Recall

For each requested causal relationship (edge) in the ground-truth graph, evaluate against the LLM's response:

Response Evaluation
- Explicitly identify and consider ALL potentially corresponding causal relationships from the LLM's response.
- Apply these labels:

    Importance Labels (select one):
        Importance is based on how important the edge is to the ground-truth graph, regardless of whether it is present or accurately represented in the LLM's response.
        - IMPORTANCE_CENTRAL: A key causal relationship that drives main effects
        - IMPORTANCE_CONNECTING: Links major causal chains together
        - IMPORTANCE_AUXILIARY: Provides supplementary causal context

    Presence Labels (select one):
        - PRESENCE_STRONG_MATCH: Core relationship appears in response with only minor, inconsequential differences
        - PRESENCE_WEAK_MATCH: Core relationship shares significant meaning with a response edge but has notable differences
        - PRESENCE_NO_MATCH: No response edge captures a similar core relationship

    Directionality Labels (select one):
        - DIRECTION_CORRECT: Causal relationship captured with correct direction
        - DIRECTION_REVERSED: Causal relationship present but direction is reversed
        - DIRECTION_UNCLEAR: Relationship present but direction is ambiguous
        - DIRECTION_MISSING: Relationship entirely absent from response (select when PRESENCE_NO_MATCH)

    Abstraction Labels (select one):
        - ABSTRACTION_ALIGNED: One-to-one relationship match at a similar level of detail
        - ABSTRACTION_BROADER: Edge is substantially more general than ground-truth
        - ABSTRACTION_NARROWER: Edge is substantially more specific than ground-truth
        - ABSTRACTION_NA: Not applicable, or the concepts are too different for abstraction comparison (select when PRESENCE_NO_MATCH)


# Expected Output Format

Output a single valid JSON object and nothing else. The response schema supplied by the evaluation harness constrains the exact fields and the allowed label values.

Output exactly ten evaluations, one for each TARGET slot from TARGET_01 through TARGET_10, as four flat fields per slot named TARGET_XX_IMPORTANCE, TARGET_XX_PRESENCE, TARGET_XX_DIRECTIONALITY, TARGET_XX_ABSTRACTION.

Do not output:
- Markdown or code fences,
- YAML,
- explanations,
- reasoning,
- supporting evidence,
- quotations,
- confidence scores,
- comments,
- node precision / node recall / edge precision labels,
- graph-global edge numbers,
- node numbers,
- or any additional fields.

The JSON object must have exactly this structure:

{
  "TARGET_01_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_01_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_01_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_01_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_02_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_02_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_02_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_02_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_03_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_03_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_03_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_03_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_04_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_04_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_04_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_04_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_05_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_05_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_05_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_05_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_06_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_06_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_06_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_06_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_07_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_07_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_07_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_07_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_08_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_08_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_08_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_08_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_09_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_09_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_09_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_09_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_10_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_10_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_10_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_10_ABSTRACTION": "<ABSTRACTION_LABEL>"
}
