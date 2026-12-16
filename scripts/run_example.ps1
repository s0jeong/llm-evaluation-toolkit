$ErrorActionPreference = "Stop"

python -m llm_eval.run_evaluation `
  --config configs/evaluation.yaml `
  --input examples/targets.jsonl `
  --output outputs/evaluation.jsonl

python -m evaluation.score `
  --predictions outputs/evaluation.jsonl `
  --annotations examples/references.synthetic.jsonl `
  --output outputs/metrics.json
