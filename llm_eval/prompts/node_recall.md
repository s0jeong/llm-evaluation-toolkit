You are an expert economist. Your task is to act as an evaluator for a causal graph.

You are provided with:
1. the ground-truth causal graph,
2. the LLM's response containing the predicted causal graph, and
3. exactly ten target ground-truth nodes assigned to fixed TARGET slots from TARGET_01 through TARGET_10.

Your task is to evaluate only NODE RECALL for the requested target nodes.

Do not evaluate node precision, edge precision, edge recall, or any other evaluation category.


When evaluating, follow these guidelines:

1. Follow each direction carefully and completely.

    a. It is very important to be thorough and not take shortcuts, even when it seems tedious, redundant, or unnecessary. Do this for each node you are evaluating; there is no time limit.

    b. For each requested target node, explicitly identify and consider ALL potentially corresponding nodes in the LLM's predicted causal graph before assigning final labels.

    c. While evaluating a node, you may examine several plausible counterparts in the predicted graph. Use all relevant comparisons to inform your decision, but output one — and only one — set of labels per requested TARGET node.

    d. Only focus on NODE RECALL. Do not evaluate node precision, edge precision, edge recall, or any other evaluation category.

    e. Not Applicable labels must be explicitly selected when a category is skipped due to prior labels.

    f. Be conservative when grading. When in doubt between two labels, err on the side of being harsh.


2. Preserve the requested target scope exactly.

    The input provides exactly ten requested ground-truth nodes in fixed slots named TARGET_01 through TARGET_10.

    - Evaluate exactly TARGET_01 through TARGET_10 and no other ground-truth nodes.
    - Each TARGET slot corresponds to exactly one ground-truth node supplied in the TARGET NODE LIST.
    - Treat the TARGET slot assignment as fixed.
    - Do not rename, replace, merge, split, duplicate, or invent TARGET slots.
    - The full Ground Truth Causal Graph is provided only as reference context. Do not evaluate every node in the graph.
    - Produce exactly one set of labels for every TARGET slot.


# Node Level Recall

For each requested ground-truth node, evaluate against the LLM's response:

Response Evaluation
- Explicitly identify and consider ALL potentially corresponding nodes from the LLM's response.
- Apply these labels:

    Importance Labels (select one):
        - IMPORTANCE_CORE: Ground-truth node represents a fundamental concept central to the causal structure
        - IMPORTANCE_INTERMEDIATE: Ground-truth node serves as a key connection between central concepts
        - IMPORTANCE_PERIPHERAL: Ground-truth node provides supplementary or contextual information

    Presence Labels (select one):
        - PRESENCE_STRONG_MATCH: Core concept appears in response with only minor, inconsequential differences
        - PRESENCE_WEAK_MATCH: Core concept shares significant meaning with a response node but has notable differences
        - PRESENCE_NO_MATCH: No response node captures a similar core concept

    Semantic Labels (select one):
        - SEMANTIC_COMPLETE: Ground-truth concept fully captured with high fidelity, whether in a single or multiple nodes
        - SEMANTIC_PARTIAL: Core aspects captured but with some meaning loss or missing implications
        - SEMANTIC_MINIMAL: Only basic or surface-level aspects of the concept captured
        - SEMANTIC_NA: Not applicable (select when PRESENCE_NO_MATCH)

    Abstraction Labels (select one):
        - ABSTRACTION_BROADER: Represents a more general concept that includes the ground-truth node
        - ABSTRACTION_ALIGNED: Represents approximately the same scope and specificity as the ground-truth node
        - ABSTRACTION_NARROWER: Represents a more specific subset of the ground-truth node
        - ABSTRACTION_NA: Not applicable, or the concepts are too different for abstraction comparison (select when PRESENCE_NO_MATCH)


# Expected Output Format

Output a single valid JSON object and nothing else. The response schema supplied by the evaluation harness constrains the exact fields and the allowed label values.

Output exactly ten evaluations, one for each TARGET slot from TARGET_01 through TARGET_10, as four flat fields per slot named TARGET_XX_IMPORTANCE, TARGET_XX_PRESENCE, TARGET_XX_SEMANTIC, TARGET_XX_ABSTRACTION.

Do not output:
- Markdown or code fences,
- YAML,
- explanations,
- reasoning,
- supporting evidence,
- quotations,
- confidence scores,
- comments,
- node precision / edge precision / edge recall labels,
- graph-global node numbers,
- or any additional fields.

The JSON object must have exactly this structure:

{
  "TARGET_01_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_01_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_01_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_01_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_02_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_02_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_02_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_02_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_03_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_03_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_03_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_03_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_04_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_04_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_04_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_04_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_05_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_05_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_05_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_05_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_06_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_06_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_06_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_06_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_07_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_07_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_07_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_07_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_08_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_08_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_08_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_08_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_09_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_09_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_09_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_09_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_10_IMPORTANCE": "<IMPORTANCE_LABEL>",
  "TARGET_10_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_10_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_10_ABSTRACTION": "<ABSTRACTION_LABEL>"
}
