# Reproducibility

To support reproducible toolkit evaluation, the following information is recorded for each experiment:

- Repository commit and source-code version.
- Input data and reference-label manifest hashes.
- Ordered evaluation-target identifiers.
- Base and Strong Judge model repositories and revisions.
- Evaluation prompt hashes.
- Receptive batch size (`B`) and maximum Strong-Judge intervention range (`K`).
- Judgment Agreement criteria and Strong-Judge acceptance policy.
- History Reset and verbatim Judgment History serialization.
- Request structure and Base-Judge Completion procedure.
- Temperature, seed, token limits, timeout, and retry settings.
- Inference backend, numerical precision, tensor parallelism, and prefix caching.
- GPU configuration and execution-time measurement settings.

## Inference Environment

The toolkit uses **vLLM 0.30.0** as the inference backend, with an OpenAI-compatible chat completion API for structured LLM judgments.

The inference environment is configured as follows:

| Setting | Value |
|---|---|
| Inference backend | vLLM 0.30.0 |
| Numerical precision | BF16 |
| Tensor parallel size | 1 |
| Maximum model context length | 65,536 |
| Maximum batched tokens | 2,048 |
| Maximum concurrent sequences | 16 |
| Prefix caching | Enabled |
| Temperature | 0.0 |
| Seed | 0 |

The Base and Strong Judges are accessed through separate model endpoints using the structured-output interface implemented in `llm_eval/client.py`.

## Validation

The toolkit provides the following validation procedures:

1. **Unit Tests:** `python -m unittest discover -s tests -v` evaluates the core algorithm, Judgment History handling, target-slot assignment, and output validation.
2. **Integration Testing:** A smoke run evaluates communication with the model server and structured JSON output processing.
3. **Full Evaluation:** The toolkit pipeline processes evaluation targets using the configured Base and Strong Judges and produces structured judgment results.

The evaluation pipeline supports all four ReCITE criteria: Node Precision (NP), Node Recall (NR), Edge Precision (EP), and Edge Recall (ER).

## Generation and Serving Configuration

The maximum number of generated tokens is determined by the evaluation criterion and the number of targets included in each request:

```python
max_tokens = int(
    target_count * per_target_max[criterion] * 1.4
) + 400
```

The criterion-specific token budgets are defined in `configs/evaluation.yaml`.

The `max_model_len` parameter is set to `65536`, representing the maximum model context length rather than the output generation limit.

The serving configuration also specifies:

- `max_num_batched_tokens`: 2048
- `max_num_seqs`: 16
- `dtype`: `bfloat16`
- `tensor_parallel_size`: 1
- `prefix_caching`: `true`

These settings define the model-serving environment used for toolkit evaluation.