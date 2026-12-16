You are an expert economist. Your task is to act as an evaluator for a causal graph.

You are provided with:
1. the original source text,
2. the ground-truth causal graph,
3. the LLM's response containing the predicted causal graph, and
4. exactly ten target edges FROM THE LLM'S RESPONSE, assigned to fixed TARGET slots from TARGET_01 through TARGET_10.

Your task is to evaluate only EDGE PRECISION for the requested target edges.

Do not evaluate node precision, node recall, edge recall, or any other evaluation category.


When evaluating, follow these guidelines:

1. Follow each direction carefully and completely.

    a. It is very important to be thorough and not take shortcuts, even when it seems tedious, redundant, or unnecessary. Do this for each edge you are evaluating; there is no time limit.

    b. For each requested target edge, explicitly identify and consider ALL potentially corresponding causal relationships in BOTH the ground-truth causal graph AND the original source text before assigning final labels.

    c. While evaluating an edge, you may examine several plausible corresponding nodes or edges. Use all relevant comparisons to inform your decision, but output one — and only one — set of labels per requested TARGET edge.

    d. Only focus on EDGE PRECISION. Do not evaluate node precision, node recall, edge recall, or any other evaluation category.

    e. Not Applicable labels must be explicitly selected when a category is skipped due to prior labels.

    f. Be conservative when grading. When in doubt between two labels, err on the side of being harsh.


2. Preserve the requested target scope exactly.

    The input provides exactly ten requested edges from the LLM's response, in fixed slots named TARGET_01 through TARGET_10.

    - Evaluate exactly TARGET_01 through TARGET_10 and no other edges.
    - Each TARGET slot corresponds to exactly one edge from the LLM's response, supplied in the TARGET EDGE LIST.
    - Treat the TARGET slot assignment as fixed.
    - Do not rename, replace, merge, split, duplicate, or invent TARGET slots.
    - The full Ground Truth Causal Graph and Generated Causal Graph are provided only as reference context. Do not evaluate every edge in either graph.
    - Produce exactly one set of labels for every TARGET slot.


# Edge Precision

For each requested edge (causal relationship) from the LLM's response, evaluate against BOTH ground-truth sources:

## 1. Ground-Truth Graph Evaluation

- Explicitly identify and consider ALL potentially corresponding edges from the ground-truth graph.
- Apply these labels:

    Presence Labels (select one):
        - PRESENCE_STRONG_MATCH: Edge connects highly similar concepts as in the ground-truth
        - PRESENCE_WEAK_MATCH: Edge connects somewhat similar concepts as in the ground-truth
        - PRESENCE_NO_MATCH: No corresponding edge exists in the ground-truth

    Directionality Labels (select one):
        - DIRECTION_CORRECT: Direction of causality matches the ground-truth
        - DIRECTION_REVERSED: Direction of causality is opposite of the ground-truth
        - DIRECTION_NA: Not applicable, or the concepts are too different for direction comparison (select when PRESENCE_NO_MATCH)

    Abstraction Labels (select one):
        - ABSTRACTION_ALIGNED: Edge represents a similar scope of relationship as the ground-truth
        - ABSTRACTION_BROADER: Edge is substantially more general than the ground-truth
        - ABSTRACTION_NARROWER: Edge is substantially more specific than the ground-truth
        - ABSTRACTION_NA: Not applicable, or the concepts are too different for abstraction comparison (select when PRESENCE_NO_MATCH)

## 2. Ground-Truth Text Evaluation

- Explicitly consider ALL relevant supporting text that describes causal relationships.
- Apply these labels:

    Evidence Labels (select one):
        - PRESENCE_GRAPH_ONLY: The causal relationship is present in the ground-truth graph (always select this if it is present there, regardless of the text)
        - PRESENCE_EXPLICIT: The causal relationship is directly stated in the text (only if not already in the graph)
        - PRESENCE_IMPLIED: The causal relationship can be reasonably inferred from the text (only if not already in the graph)
        - PRESENCE_NO_MATCH: No text supports this causal relationship (only if not already in the graph)

    Inference Labels (select one):
        - INFERENCE_DIRECT: The relationship matches the text's explicit causal claims
        - INFERENCE_DERIVED: The relationship logically follows from the text
        - INFERENCE_STRETCHED: The relationship is possible but only weakly supported
        - INFERENCE_NA: Not applicable, or the relationship does not exist (select when PRESENCE_NO_MATCH)

    Abstraction Labels (select one):
        - ABSTRACTION_ALIGNED: Matches the granularity of the text's causal claims
        - ABSTRACTION_BROADER: Generalizes multiple textual relationships
        - ABSTRACTION_NARROWER: Specifies a subset of the text's causal claims
        - ABSTRACTION_NA: Not applicable, or the concepts are too different for abstraction comparison (select when PRESENCE_NO_MATCH)


# Expected Output Format

Output a single valid JSON object and nothing else. The response schema supplied by the evaluation harness constrains the exact fields and the allowed label values.

Output exactly ten evaluations, one for each TARGET slot from TARGET_01 through TARGET_10, as six flat fields per slot named TARGET_XX_GRAPH_PRESENCE, TARGET_XX_GRAPH_DIRECTIONALITY, TARGET_XX_GRAPH_ABSTRACTION, TARGET_XX_TEXT_PRESENCE, TARGET_XX_TEXT_INFERENCE, TARGET_XX_TEXT_ABSTRACTION.

Do not output:
- Markdown or code fences,
- YAML,
- explanations,
- reasoning,
- supporting evidence,
- quotations,
- confidence scores,
- comments,
- node precision / node recall / edge recall labels,
- graph-global edge numbers,
- node numbers,
- or any additional fields.

The JSON object must have exactly this structure:

{
  "TARGET_01_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_01_GRAPH_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_01_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_01_TEXT_PRESENCE": "<EVIDENCE_LABEL>",
  "TARGET_01_TEXT_INFERENCE": "<INFERENCE_LABEL>",
  "TARGET_01_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_02_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_02_GRAPH_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_02_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_02_TEXT_PRESENCE": "<EVIDENCE_LABEL>",
  "TARGET_02_TEXT_INFERENCE": "<INFERENCE_LABEL>",
  "TARGET_02_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_03_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_03_GRAPH_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_03_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_03_TEXT_PRESENCE": "<EVIDENCE_LABEL>",
  "TARGET_03_TEXT_INFERENCE": "<INFERENCE_LABEL>",
  "TARGET_03_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_04_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_04_GRAPH_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_04_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_04_TEXT_PRESENCE": "<EVIDENCE_LABEL>",
  "TARGET_04_TEXT_INFERENCE": "<INFERENCE_LABEL>",
  "TARGET_04_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_05_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_05_GRAPH_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_05_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_05_TEXT_PRESENCE": "<EVIDENCE_LABEL>",
  "TARGET_05_TEXT_INFERENCE": "<INFERENCE_LABEL>",
  "TARGET_05_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_06_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_06_GRAPH_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_06_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_06_TEXT_PRESENCE": "<EVIDENCE_LABEL>",
  "TARGET_06_TEXT_INFERENCE": "<INFERENCE_LABEL>",
  "TARGET_06_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_07_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_07_GRAPH_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_07_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_07_TEXT_PRESENCE": "<EVIDENCE_LABEL>",
  "TARGET_07_TEXT_INFERENCE": "<INFERENCE_LABEL>",
  "TARGET_07_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_08_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_08_GRAPH_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_08_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_08_TEXT_PRESENCE": "<EVIDENCE_LABEL>",
  "TARGET_08_TEXT_INFERENCE": "<INFERENCE_LABEL>",
  "TARGET_08_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_09_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_09_GRAPH_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_09_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_09_TEXT_PRESENCE": "<EVIDENCE_LABEL>",
  "TARGET_09_TEXT_INFERENCE": "<INFERENCE_LABEL>",
  "TARGET_09_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_10_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_10_GRAPH_DIRECTIONALITY": "<DIRECTION_LABEL>",
  "TARGET_10_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_10_TEXT_PRESENCE": "<EVIDENCE_LABEL>",
  "TARGET_10_TEXT_INFERENCE": "<INFERENCE_LABEL>",
  "TARGET_10_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>"
}
