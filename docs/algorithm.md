# LLM Evaluation Toolkit algorithm

Each `(sample_id, criterion)` pair defines an ordered target sequence. The toolkit
partitions that sequence into receptive batches of at most `B` targets and
starts every batch with empty accepted-judgment history.

For each of the first at most `K` targets, while intervention is active, the
Base and Strong Judges receive the same target, graphs, source text when
required, and accepted pre-target history. They generate independent
structured judgments. The Strong judgment is accepted, and its verbatim raw
JSON response is appended to batch-local history. Target identifiers and
execution metadata are stored separately. Intervention stops when the two
judgments match on every
required categorical field or when `K` Strong calls have been made.

Each intervention uses its actual receptive-batch output slot. The first,
second, and third targets therefore request `TARGET_01`, `TARGET_02`, and
`TARGET_03` directly in the prompt, constrained schema, model output, parser,
and stored metadata. Outputs are not renamed after generation.

After intervention stops, all remaining batch targets are emitted in target
order by one structured Base-Judge request. This operation is called
Base-Judge Completion. It is one packed structured completion, preserves
target order, and includes the accepted
Strong prefix in the request context.

Judgment Agreement controls Adaptive Early Stopping; it is not an accuracy measurement.
Accuracy is computed later against a separately supplied reference-label file.

## Default configuration

```text
B = 10
K = 3
judgment agreement = exact match on all required criterion fields
intervention acceptance = Strong Judge
history serialization = verbatim accepted Strong JSON
History Reset = receptive-batch boundary
temperature = 0
seed = 0
```

## Baselines

The included single-Judge runner evaluates up to ten targets per packed
request and retains accepted history across continuation requests belonging to
the same ordered sequence. This request granularity must be recorded when
comparing results with archived baseline runs.

