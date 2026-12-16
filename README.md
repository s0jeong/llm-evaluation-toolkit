# LLM Evaluation Toolkit

LLM Evaluation Toolkit is a Python toolkit for structured LLM-based causal graph evaluation. It combines a Base Judge with selective Strong-Judge Intervention, receptive batching, Adaptive Early Stopping, and Base-Judge Completion to reduce error propagation during sequential evaluation.

The toolkit evaluates four ReCITE criteria:

- **Node Precision (NP)**
- **Node Recall (NR)**
- **Edge Precision (EP)**
- **Edge Recall (ER)**

The framework uses structured categorical judgments to evaluate semantic correspondence between reference and predicted causal graphs.

## Key Features

- **Receptive Batching:** Divides ordered evaluation sequences into receptive batches of up to `B=10` targets.
- **History Reset:** Resets the accepted Judgment History at each receptive-batch boundary.
- **Strong-Judge Intervention:** Uses independent Base and Strong judgments for early targets.
- **Judgment Agreement:** Compares all required categorical fields between Base and Strong judgments.
- **Strong-Judge Acceptance:** Accepts the Strong Judge's response during intervention.
- **Adaptive Early Stopping:** Stops intervention when the judgments agree or after at most `K=3` Strong-Judge calls.
- **Base-Judge Completion:** Evaluates all remaining targets in a receptive batch using one structured Base-Judge request.
- **Structured Evaluation:** Supports criterion-specific categorical labels for NP, NR, EP, and ER.
- **Evaluation Metrics:** Computes field-level categorical agreement and optional aggregated evaluation metrics.

## Evaluation Workflow

The toolkit processes each ordered evaluation sequence using receptive batches.

### 1. Receptive Batching

Each `(sample_id, criterion)` pair defines an ordered sequence of evaluation targets.

The sequence is divided into receptive batches of at most `B` targets. Each receptive batch starts with an empty accepted Judgment History.

The default receptive batch size is `B=10`.

### 2. Strong-Judge Intervention

For the first target in a receptive batch, the Base and Strong Judges independently generate structured judgments using the same evaluation context.

The evaluation context includes:

- Source text, when required by the evaluation criterion.
- Reference causal graph.
- Predicted causal graph.
- Current evaluation target.
- Accepted Judgment History from preceding targets in the receptive batch.

The Strong Judge's judgment is accepted and its original JSON response is preserved in the batch-local Judgment History.

For subsequent intervention targets, the accepted Strong-Judge responses from previous intervention positions are included in the evaluation context.

Intervention uses the target's actual receptive-batch position:

- Target 1: `TARGET_01`
- Target 2: `TARGET_02`
- Target 3: `TARGET_03`

These identifiers are preserved in the evaluation prompts, structured-output schemas, and model responses.

### 3. Judgment Agreement and Adaptive Early Stopping

Judgment Agreement is determined by exact matching across all required categorical fields for the corresponding evaluation criterion.

If the Base and Strong judgments agree, Strong-Judge Intervention stops.

If they disagree, intervention continues to the next target until agreement is reached or the maximum number of Strong-Judge calls (`K=3`) is reached.

The Strong Judge's judgment is accepted at every intervention position, regardless of whether the two judges agree.

### 4. Base-Judge Completion

After Strong-Judge Intervention stops, the Base Judge evaluates all remaining targets in the current receptive batch.

The remaining targets are evaluated in a single structured completion request while preserving their original order.

The request includes the complete accepted Strong-Judge prefix, preserving the original JSON responses from the intervention stage.

### 5. History Reset

At the beginning of the next receptive batch, Judgment History is reset.

This limits the evaluation history to the current receptive batch and prevents earlier accepted judgments from being carried into subsequent batches.

## Repository Structure

```text
llm-evaluation-toolkit/
├── llm_eval/
│   ├── __init__.py
│   ├── client.py
│   ├── data.py
│   ├── prompts.py
│   ├── run_evaluation.py
│   ├── run_single_judge.py
│   ├── schemas.py
│   └── prompts/
│       ├── node_precision.md
│       ├── node_recall.md
│       ├── edge_precision.md
│       └── edge_recall.md
├── configs/
│   └── evaluation.yaml
├── docs/
│   ├── algorithm.md
│   ├── data.md
│   └── reproducibility.md
├── evaluation/
│   ├── __init__.py
│   └── score.py
├── examples/
│   ├── targets.jsonl
│   ├── references.synthetic.jsonl
│   └── resource_template.json
├── provenance/
│   └── test_104.json
├── scripts/
│   ├── run_example.ps1
│   └── validate_test_input.py
├── tests/
│   ├── test_evaluation_workflow.py
│   ├── test_client_contract.py
│   ├── test_core.py
│   ├── test_dependencies.py
│   ├── test_evaluation_validation.py
│   ├── test_mock_server.py
│   └── test_package_resources.py
├── .gitignore
├── LICENSE
├── README.md
├── pyproject.toml
└── requirements.txt
```

## Requirements

The toolkit requires:

- Python 3.10 or later.
- An OpenAI-compatible chat-completion endpoint for each Judge.
- A model-serving backend supporting constrained structured JSON outputs.

The default model configuration uses:

| Role | Model |
|---|---|
| Base Judge | `Qwen/Qwen3.5-2B` |
| Strong Judge | `Qwen/Qwen3.5-9B` |

Model identifiers and API endpoints are configured in `configs/evaluation.yaml`.

### Inference Environment

The configured inference environment uses vLLM 0.30.0 with the following serving settings:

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

The Base and Strong Judges are served through separate endpoints.

The toolkit client communicates with these endpoints using the structured-output interface implemented in `llm_eval/client.py`.

Model servers and model weights are managed separately from this repository.

## Installation

Clone the repository:

```bash
git clone https://github.com/s0jeong/llm-evaluation-toolkit.git
cd llm-evaluation-toolkit
```

Create and activate a Python virtual environment:

```bash
python -m venv .venv
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Alternatively, install the toolkit in editable mode:

```bash
python -m pip install -e .
```

## Data Preparation

### Target JSONL

The toolkit accepts JSONL input files containing ordered evaluation targets.

Each nonempty line contains one evaluation target with the following fields:

- `sample_id`: Graph or document identifier.
- `criterion`: Evaluation criterion.
- `target_id`: Unique evaluation-target identifier.
- `target`: Node or edge to be evaluated.
- `source_text`: Source document text.
- `reference_graph`: Reference causal graph.
- `predicted_graph`: Predicted causal graph.
- `position`: Original target position.

Adjacent rows with the same `sample_id` and `criterion` form an evaluation sequence.

The original target order is preserved during evaluation.

For the complete data format, see `docs/data.md`.

### Final Test Split

The default `Test` profile uses the predefined Final Test split of the ReCITE dataset.

The Final Test population consists of **104 graphs and 12,031 evaluation targets** from the full ReCITE collection of 292 graphs.

| Criterion | Number of Targets |
|---|---:|
| Node Precision (NP) | 2,486 |
| Node Recall (NR) | 2,558 |
| Edge Precision (EP) | 3,083 |
| Edge Recall (ER) | 3,904 |
| **Total** | **12,031** |

The graph identifiers and expected target counts are defined in `provenance/test_104.json`.

The target population includes all evaluation targets from the original ordering procedure, including complete batches and remaining targets.

### Input Validation

The repository provides an input validation script for the Final Test population.

To validate a prepared Final Test JSONL file:

```bash
python scripts/validate_test_input.py \
  --input data/test_targets.jsonl \
  --provenance provenance/test_104.json
```

The script checks:

- Expected graph count and graph identifiers.
- Total evaluation-target count.
- Criterion-specific target counts.
- Duplicate or invalid target identifiers.
- Invalid evaluation criteria.

The expected population is read from `provenance/test_104.json`.

The example path `data/test_targets.jsonl` should be replaced with the location of the prepared benchmark input.

### Data Availability

Benchmark source texts, causal graphs, model outputs, and reference labels are not redistributed in this repository.

The files in `examples/` are synthetic and demonstrate the expected input and reference-label formats.

Users must prepare the required benchmark data in accordance with the applicable dataset licenses and evaluation protocols.

## Usage

Before running inference, configure the Base and Strong model identifiers and endpoints in `configs/evaluation.yaml`.

The following examples use the synthetic input file included in this repository.

### Base-Judge-Only Evaluation

```bash
python -m llm_eval.run_single_judge \
  --config configs/evaluation.yaml \
  --role base \
  --input examples/targets.jsonl \
  --output outputs/base.jsonl
```

### Strong-Judge-Only Evaluation

```bash
python -m llm_eval.run_single_judge \
  --config configs/evaluation.yaml \
  --role strong \
  --input examples/targets.jsonl \
  --output outputs/strong.jsonl
```

### Multi-Judge Evaluation

```bash
python -m llm_eval.run_evaluation \
  --config configs/evaluation.yaml \
  --input examples/targets.jsonl \
  --output outputs/evaluation.jsonl
```

The toolkit applies Strong-Judge Intervention, Judgment Agreement, Adaptive Early Stopping, and Base-Judge Completion to each receptive batch.

The evaluation results are saved in JSONL format.

The inference pipeline also supports checkpointing completed receptive batches and resuming evaluation from an existing validated output file.

## Evaluation

The repository includes `evaluation/score.py` for comparing Judge outputs with reference labels.

### Field-Level Categorical Agreement

For each evaluation target, field-level categorical agreement is computed as the proportion of required categorical fields that exactly match the reference labels.

Criterion-level agreement is calculated by averaging target-level agreement scores.

The four evaluation criteria are reported separately:

- NP
- NR
- EP
- ER

Field-level categorical agreement is different from the Judgment Agreement used for Adaptive Early Stopping.

**Judgment Agreement** requires exact agreement between Base and Strong judgments across all required fields.

**Field-level categorical agreement** measures how closely an accepted judgment matches an externally supplied reference-label record.

### Evaluation Command

```bash
python -m evaluation.score \
  --predictions outputs/evaluation.jsonl \
  --annotations examples/references.synthetic.jsonl \
  --expected-targets 2 \
  --output outputs/metrics.json
```

This example evaluates the two synthetic Edge Precision targets included in `examples/`.

The evaluation script validates target identifiers, reference-label coverage, and criterion consistency.

### Additional Evaluation Metrics

The evaluation utilities also support:

- **Node F1:** Harmonic mean of NP and NR agreement scores.
- **Edge F1:** Harmonic mean of EP and ER agreement scores.
- **Quality:** Geometric mean of Node F1 and Edge F1.
- **QNRE:** Optional resource-efficiency metric combining evaluation quality with runtime and memory information.

These aggregated metrics use Judge agreement scores and should not be confused with direct causal-graph generation performance.

Optional resource information can be provided using the format shown in `examples/resource_template.json`. The template values must be replaced with valid measured values before resource-based scoring.

## Testing

The repository provides offline unit and integration tests for the toolkit pipeline.

Run the complete test suite:

```bash
python -m unittest discover -s tests -v
```

The test suite covers:

- Receptive batching and target ordering.
- Structured-output schemas for NP, NR, EP, and ER.
- Strong-Judge Intervention.
- Judgment Agreement and Adaptive Early Stopping.
- Base-Judge Completion.
- Accepted Judgment History serialization.
- History Reset at receptive-batch boundaries.
- Evaluation-output validation.
- Client request and response handling.
- Local mock-server communication.
- Prompt resource loading.

These tests validate the software logic without requiring model inference on the complete benchmark dataset.

## Reproducibility

The default toolkit configuration is defined in `configs/evaluation.yaml`.

Key methodological settings include:

| Parameter | Default |
|---|---|
| Receptive batch size (`B`) | 10 |
| Maximum Strong-Judge calls (`K`) | 3 |
| Judgment Agreement | Exact match across all required fields |
| Intervention acceptance | Strong Judge |
| Judgment History | Verbatim accepted Strong-Judge JSON |
| History Reset | At each receptive-batch boundary |
| Base-Judge Completion | One structured request for remaining targets |
| Prefix caching | Enabled |
| Temperature | 0.0 |
| Seed | 0 |

For reproducible evaluation, experiment records should include the repository version, input and reference-label information, target ordering, model identifiers, prompt versions, generation parameters, and serving configuration.

Additional implementation and reproducibility details are provided in:

- `docs/algorithm.md`
- `docs/data.md`
- `docs/reproducibility.md`

## Acknowledgement

This work was supported by the Institute of Information & Communications Technology Planning & Evaluation (IITP) grant funded by the Korea government (MSIT) [RS-2021-II211341, Artificial Intelligence Graduate School Program (Chung-Ang University)].

This work was supported by Institute of Information & communications Technology Planning & Evaluation (IITP) under the Leading Generative AI Human Resources Development (IITP-2026-RS-2026-25546026) grant funded by the Korea government (MSIT).

This work was partly supported by the Institute of Information & Communications Technology Planning & Evaluation (IITP, AI Computing Support Project for R&D) grant funded by the Korea government (MSIT) (RS-2026-25505492, High-Performance Research AI Computing Infrastructure Support at the 2 PFLOPS Scale, 33%).

## License

This software is distributed under the [MIT License](LICENSE).

## Citation

This repository is a research software implementation. Please cite the software and its associated manuscript when the bibliographic information becomes available. The software name is a distribution name, not a claim of a separate research contribution.
