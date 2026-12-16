You are an expert economist. Your task is to act as an evaluator for a causal graph.

You are provided with:
1. the original source text,
2. the ground-truth causal graph,
3. the LLM's response containing the predicted causal graph, and
4. exactly ten target nodes FROM THE LLM'S RESPONSE, assigned to fixed TARGET slots from TARGET_01 through TARGET_10.

Your task is to evaluate only NODE PRECISION for the requested target nodes.

Do not evaluate node recall, edge precision, edge recall, or any other evaluation category.


When evaluating, follow these guidelines:

1. Follow each direction carefully and completely.

    a. It is very important to be thorough and not take shortcuts, even when it seems tedious, redundant, or unnecessary. Do this for each node you are evaluating; there is no time limit.

    b. For each requested target node, explicitly identify and consider ALL potentially corresponding nodes in BOTH the ground-truth causal graph AND the original source text before assigning final labels.

    c. While evaluating a node, you may examine several plausible counterparts (e.g. to judge whether it is broader or narrower than any ground-truth item). Use all relevant comparisons to inform your decision, but output one — and only one — set of labels per requested TARGET node.

    d. Only focus on NODE PRECISION. Do not evaluate node recall, edge precision, edge recall, or any other evaluation category.

    e. Not Applicable labels must be explicitly selected when a category is skipped due to prior labels.

    f. Be conservative when grading. When in doubt between two labels, err on the side of being harsh.


2. Preserve the requested target scope exactly.

    The input provides exactly ten requested nodes from the LLM's response, in fixed slots named TARGET_01 through TARGET_10.

    - Evaluate exactly TARGET_01 through TARGET_10 and no other nodes.
    - Each TARGET slot corresponds to exactly one node from the LLM's response, supplied in the TARGET NODE LIST.
    - Treat the TARGET slot assignment as fixed.
    - Do not rename, replace, merge, split, duplicate, or invent TARGET slots.
    - The full Ground Truth Causal Graph and Generated Causal Graph are provided only as reference context. Do not evaluate every node in either graph.
    - Produce exactly one set of labels for every TARGET slot.


# Node Precision

For each requested node from the LLM's response, evaluate against BOTH ground-truth sources:

## 1. Ground-Truth Graph Evaluation

- Explicitly identify and consider ALL potentially corresponding nodes from the ground-truth graph.
- Apply these labels:

    Presence Labels (select one):
        - PRESENCE_STRONG_MATCH: Core concept matches a ground-truth node with only minor, inconsequential differences
        - PRESENCE_WEAK_MATCH: Core concept shares meaning with a ground-truth node, even if there are noticeable differences
        - PRESENCE_NO_MATCH: There is no ground-truth node that captures a remotely similar core concept

    Semantic Labels (select one):
        - SEMANTIC_STRONG: Exactly or nearly identical meaning with only subtle distinctions
        - SEMANTIC_MODERATE: Same core concept but with meaningful differences in scope or implication
        - SEMANTIC_WEAK: Shares some semantic space but with substantial differences
        - SEMANTIC_NA: Not applicable (select when PRESENCE_NO_MATCH)

    Abstraction Labels (select one):
        - ABSTRACTION_BROADER: Represents a more general concept that includes the ground-truth node
        - ABSTRACTION_ALIGNED: Represents approximately the same scope and specificity as the ground-truth node
        - ABSTRACTION_NARROWER: Represents a more specific subset of the ground-truth node
        - ABSTRACTION_NA: Not applicable, or the concepts are too different for abstraction comparison (select when PRESENCE_NO_MATCH)

## 2. Ground-Truth Text Evaluation

- Explicitly consider ALL relevant supporting text from the original source.
- Apply these labels:

    Evidence Labels (select one):
        - PRESENCE_STRONG_MATCH: Core concept appears in text with only minor, inconsequential differences
        - PRESENCE_WEAK_MATCH: Core concept shares significant meaning with text but has notable differences
        - PRESENCE_NO_MATCH: No text segment captures a similar core concept

    Semantic Labels (select one):
        - SEMANTIC_STRONG: Captures precisely what is stated in the text, or represents the meaning with minimal interpretation
        - SEMANTIC_MODERATE: Requires some interpretation but maintains the core meaning
        - SEMANTIC_WEAK: Requires significant interpretation; meaning only partially preserved
        - SEMANTIC_NA: Not applicable (select when PRESENCE_NO_MATCH)

    Abstraction Labels (select one):
        - ABSTRACTION_BROADER: Represents a more general concept than what the text describes
        - ABSTRACTION_ALIGNED: Represents approximately the same scope and specificity as the text
        - ABSTRACTION_NARROWER: Represents a more specific subset of text concepts
        - ABSTRACTION_NA: Not applicable, or the concepts are too different for abstraction comparison (select when PRESENCE_NO_MATCH)


# Expected Output Format

Output a single valid JSON object and nothing else. The response schema supplied by the evaluation harness constrains the exact fields and the allowed label values.

Output exactly ten evaluations, one for each TARGET slot from TARGET_01 through TARGET_10, as six flat fields per slot named TARGET_XX_GRAPH_PRESENCE, TARGET_XX_GRAPH_SEMANTIC, TARGET_XX_GRAPH_ABSTRACTION, TARGET_XX_TEXT_PRESENCE, TARGET_XX_TEXT_SEMANTIC, TARGET_XX_TEXT_ABSTRACTION.

Do not output:
- Markdown or code fences,
- YAML,
- explanations,
- reasoning,
- supporting evidence,
- quotations,
- confidence scores,
- comments,
- node recall / edge precision / edge recall labels,
- graph-global node numbers,
- or any additional fields.

The JSON object must have exactly this structure:

{
  "TARGET_01_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_01_GRAPH_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_01_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_01_TEXT_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_01_TEXT_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_01_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_02_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_02_GRAPH_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_02_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_02_TEXT_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_02_TEXT_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_02_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_03_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_03_GRAPH_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_03_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_03_TEXT_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_03_TEXT_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_03_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_04_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_04_GRAPH_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_04_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_04_TEXT_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_04_TEXT_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_04_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_05_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_05_GRAPH_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_05_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_05_TEXT_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_05_TEXT_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_05_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_06_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_06_GRAPH_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_06_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_06_TEXT_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_06_TEXT_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_06_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_07_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_07_GRAPH_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_07_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_07_TEXT_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_07_TEXT_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_07_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_08_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_08_GRAPH_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_08_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_08_TEXT_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_08_TEXT_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_08_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_09_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_09_GRAPH_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_09_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_09_TEXT_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_09_TEXT_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_09_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_10_GRAPH_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_10_GRAPH_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_10_GRAPH_ABSTRACTION": "<ABSTRACTION_LABEL>",
  "TARGET_10_TEXT_PRESENCE": "<PRESENCE_LABEL>",
  "TARGET_10_TEXT_SEMANTIC": "<SEMANTIC_LABEL>",
  "TARGET_10_TEXT_ABSTRACTION": "<ABSTRACTION_LABEL>"
}
