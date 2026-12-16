# Data and Reference-Label Formats

## Target JSONL

Every nonempty line is a JSON object with the following fields:

- `sample_id`: Stable graph or document identifier.
- `criterion`: `node_precision`, `node_recall`, `edge_precision`, or `edge_recall`.
- `target_id`: Globally stable evaluation-target identifier.
- `target`: Node text or `source -> target` edge text.
- `source_text`: Required for precision criteria and optional for recall.
- `reference_graph`: Object containing `nodes` and directed `edges`.
- `predicted_graph`: Object containing `nodes` and directed `edges`.
- `position`: Original target order. Input rows must already be ordered.

Adjacent rows with the same `sample_id` and `criterion` form an evaluation sequence. The loader preserves the input order and does not reorder rows.

## Reference-Label JSONL

Each row contains `target_id`, `criterion`, and `labels`.

The `labels` object must contain exactly the required categorical fields for the corresponding evaluation criterion.

Reference labels are provided as external inputs. Their source and annotation protocol must be documented by the user, as the scoring code does not infer this information.

## Test Profile: Final Test Split

The default `Test` profile uses the predefined Final Test split of the ReCITE dataset, consisting of **104 graphs** from the full collection of 292 graphs.

The Test set contains **12,031 evaluation targets** across four evaluation criteria:

| Criterion | Number of Targets |
|---|---:|
| Node Precision (NP) | 2,486 |
| Node Recall (NR) | 2,558 |
| Edge Precision (EP) | 3,083 |
| Edge Recall (ER) | 3,904 |
| **Total** | **12,031** |

The target counts include all evaluation targets from the original target-order construction, covering both complete batches and remaining targets.

The Test graph identifiers and split information are provided in `provenance/test_104.json`.

Evaluation targets are organized by graph and criterion, preserving their original order for sequential judging.

## Data Availability

This repository does not redistribute benchmark source texts, causal graphs, model outputs, or reference labels.

Users must prepare the required data and reference-label files in accordance with the applicable dataset licenses and evaluation protocols.