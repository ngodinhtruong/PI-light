# PI-Light v3.1 — Financial Sentiment Classification

Research code for **PI-guided difficulty-adaptive computation and compact WordPiece vocabulary** in financial sentiment analysis. This repository reorganizes four supplied Jupyter notebooks into executable Python modules, following the experimental layout of `Example-based-AI-Interpretation`.

The repository supports three complementary experiment groups: PI-Light on multiple BERT backbones, independent original Dense BERT backbones, and six recent efficiency-method adaptations on a common BERT-Mini backbone. The original source notebooks are retained without cell outputs for traceability.

> **Status:** refactored research code, not a new validated experimental release. The supplied PI-Light source uses BERT-Mini. Cross-backbone PI-Light is a new integration of that implementation with the backbone registry from the supplied Dense reference; full GPU runs and parity with the missing cross-backbone notebooks have not been verified.

## 1. Repository layout

```text
pi-light-research-code/
├── main.py                       # experiment launcher
├── requirements.txt
├── requirements-dev.txt
├── configs/defaults.json         # CLI defaults
├── experiments/                  # executable experiment entry points
│   ├── pi_light.py
│   ├── dense_backbones.py
│   ├── ceebert.py
│   ├── apt.py
│   ├── ig_pruning.py
│   ├── pickybpe.py
│   ├── ad_tp.py
│   ├── skipgpt.py
│   ├── full_bert_mini.py
│   └── ...                       # dispatcher and common setup
├── src/
│   ├── common/                   # dataset and backbone registry
│   ├── pi_light/                 # PI40, routing, FLOPs budget, vocabulary, training
│   ├── recent_baselines/         # CeeBERT, APT, IG-Pruning, PickyBPE
│   ├── adaptive_baselines/       # AD-TP, SkipGPT, dense teacher
│   └── dense_backbones/          # independent Dense BERT training
├── data/README.md                # dataset access and preprocessing
├── results/README.md             # generated outputs
├── scripts/collect_results.py    # aggregate completed experiment jobs
├── tests/                        # offline algorithm/CLI/data tests
├── notebooks/                    # original notebook source only
└── docs/                         # source mapping and release checklist
```

## 2. Installation

Use a clean Python 3.10–3.12 environment (recommended) and install the correct PyTorch build for the target CPU or CUDA platform. Internet is required for the first pretrained model/data downloads and for the PickyBPE repository.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py --help
```

The requirements describe a proposed compatible environment, not an exact lockfile of the notebook executions. Record `python -m pip freeze` and the model/dataset revisions from the final run. Check the upstream PickyBPE dependencies if running that method.

## 3. Data

Default PI-Light and Dense experiments use DS100 (Financial PhraseBank AllAgree), FiQA 2018, and Twitter Financial News Sentiment. Recent/adaptive baselines also include SEntFiN. The common data loader follows the notebook source selection, preprocessing, class mapping, and fixed split seed. See [data/README.md](data/README.md) for direct access links and preprocessing details. No datasets are bundled.

## 4. Backbones

| CLI key | Pretrained checkpoint | PI-Light | Dense standalone |
| --- | --- | --- | --- |
| `bert_tiny` | `prajjwal1/bert-tiny` | Extension | Yes |
| `bert_mini` | `prajjwal1/bert-mini` | Supplied original method | Yes |
| `bert_small` | `prajjwal1/bert-small` | Extension | Yes |
| `bert_medium` | `prajjwal1/bert-medium` | Extension | Yes |
| `finbert_pretrain` | `yiyanghkust/finbert-pretrain` | Extension | Yes |

FinBERT uses its checkpoint vocabulary, **not** `bert-base-uncased` and not sentiment-fine-tuned FinBERT. All five backbones use their own actual geometry. The PI-Light method trains a full-vocabulary routed model first, constructs the PI-aware compact vocabulary (K=4000), warm-starts a compact embedding model, and evaluates with hard routing. The Dense experiment runs the unmodified full-vocabulary encoder with every Attention/FFN active and without PI, routing, or vocabulary pruning.

## 5. Run experiments

All commands are launched from the repository root. Use `--dry-run` to inspect the grid without loading PyTorch or downloading models. Each selected backbone and experiment is isolated in a fresh Python process.

### PI-Light (proposed method)

```bash
# Original method and default 3 datasets x 3 seeds
python main.py --experiment pi_light --backbone bert_mini

# One backbone/dataset/seed
python main.py --experiment pi_light --backbone finbert_pretrain --dataset ds100 --seed 42

# Cross-backbone grid (extension)
python main.py --experiment pi_light --backbone all

# Budget ablations from the supplied method
python main.py --experiment pi_light --backbone bert_mini --budget-mode pi_adaptive_gate
python main.py --experiment pi_light --backbone bert_mini --budget-mode fixed_gate
```

Default `pi_adaptive_flops`: PI-derived budgets in [0.25, 0.75], zero-evidence fallback 0.50, FP32 FLOPs budget loss. `pi_adaptive_gate` optimizes active gate ratio rather than FLOPs; `fixed_gate` targets 0.50. These are the supplied budget modes, not the missing cross-backbone 2x2 ablation experiments.

### Independent original Dense backbones

```bash
# Standard Dense BERT reference, one phase
python main.py --experiment dense --backbone all --dense-stages 1

# Also evaluate the second ordinary Dense fine-tuning phase (duration control)
python main.py --experiment dense --backbone all --dense-stages 2

# Run independently on a specific model
python main.py --experiment dense --backbone bert_small --dataset fiqa2018 --seed 42
```

Use `dense_stage1` for the ordinary Dense-versus-PI-Light comparison. `dense_stage2` controls for the second optimization stage but is still dense training. By default `--dense-stages 2` retains the notebook setting. `--keep-checkpoints` keeps dense checkpoints after evaluation.

### Recent baseline methods (BERT-Mini adaptations)

| CLI experiment | Implementation |
| --- | --- |
| `ceebert` | Multi-exit confidence-based early exit |
| `apt` | APT-style physical structured attention/FFN pruning |
| `ig_pruning` | Input-guided layer-mask selection |
| `pickybpe` | Official tokenizer training integrated with BERT-Mini embedding remapping |
| `ad_tp` | AD-TP style integrated-gradient supervision and adaptive token pruning |
| `skipgpt` | Separate token-wise Attention/FFN routers, ST Gumbel, LoRA recovery |
| `full_bert_mini` | Original dense reference of the recent-baselines notebook (separate from the Dense MLP backbone comparison) |

```bash
python main.py --experiment ceebert
python main.py --experiment apt
python main.py --experiment ig_pruning
python main.py --experiment pickybpe
python main.py --experiment ad_tp
python main.py --experiment skipgpt
python main.py --experiment full_bert_mini
# Six efficiency-method adaptations
python main.py --experiment baselines
```

Standalone scripts are also executable, e.g. `python -m experiments.skipgpt --dataset ds100 --seed 42` or `python -m experiments.dense_backbones --backbone bert_mini`. Baselines are supplied BERT-Mini adaptations, not exact official reproductions on their native architectures/tasks. AD-TP and SkipGPT use FP32; preserve this distinction when comparing efficiency with mixed-precision runs.

### Full experiment plan and batch protocol

```bash
# Plan all 17 experiment/backbone jobs; no training yet
python main.py --experiment all --backbone all --dry-run
# Execute all jobs on a CUDA device
python main.py --experiment all --backbone all --device cuda
# Small debugging run; NOT paper results
python main.py --experiment pi_light --backbone bert_mini --dataset ds100 --seed 42 --max-epochs 1 --run-name debug
```

Defaults: seeds 42/123/2026, split seed 42, max sequence length 160, max 50 epochs per principal stage, early stopping patience 15, and vocab K=4000. `--batch-protocol effective128` uses microbatch/accumulation settings from the Dense notebook; `--batch-protocol per_backbone` uses its alternate Kaggle batch settings. Always match the protocol used by the paper's original PI-Light runs. External baselines preserve the BERT-Mini notebook batch size of 128 and method-specific schedules (such as APT post-prune or SkipGPT router epochs). The CLI permits changing the main epoch cap but does not make every algorithm-specific substage a one-epoch run.

## 6. Outputs and evaluation

Each job has an isolated result directory keyed by experiment, backbone, training protocol, selection and configuration. The launcher records the actual device and package versions; dataset manifests record split checksums. By default rerunning the same job can reuse its compatible checkpoints, while `--force-retrain` rebuilds checkpoints. Use `--run-name` to create a separate replicate or changed environment. Outputs include seed-level test metrics, validation history, prediction files, routing/budget diagnostics and summaries, according to the original experiment. Raw dataset text and large checkpoints should not be published without review.

```bash
python scripts/collect_results.py --results-root results
```

The collector creates `results/collected/all_test_raw.csv` and `all_test_summary.csv`. It excludes incomplete jobs and does not pool distinct configurations/replicates. Check seed completion and split fingerprints before publication. PI-Light's original within-method parameter reduction uses the full-vocabulary routed model as denominator; compute a separate Dense-relative reduction from matched Dense/PI-Light `params_m` values for the backbone comparison. Estimated Attention/FFN FLOPs exclude other overhead; report measured latency and precision separately. GPU latency/VRAM may be NaN on CPU.

## 7. Verification

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover experiment planning, local synthetic dataset splitting, PI40/budget arithmetic, AD-TP and SkipGPT primitives, module imports, and a tiny randomly initialized BERT forward/backward. The full Transformer-dependent tests require the real Transformers installation. See [docs/REFACTOR_NOTES.md](docs/REFACTOR_NOTES.md) for provenance, deliberate changes, remaining validation tasks, and release checklist.

## 8. Upstream method provenance

- [CeeBERT](https://github.com/Div290/CeeBERT)
- [APT](https://github.com/ROIM1998/APT)
- [IG-Pruning](https://github.com/ictnlp/IG-Pruning)
- [PickyBPE](https://github.com/pchizhov/picky_bpe)
- [AD-TP (NeurIPS 2025)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4b9d42d1105cd1e4fb64ab96a1f4b8b6-Abstract-Conference.html)
- [SkipGPT (ICML 2025)](https://proceedings.mlr.press/v267/zhao25ab.html) and [official code](https://github.com/EIT-NLP/SkipGPT)

These links are retained from the source notebooks. The published paper must accurately describe adapted methods and their original sources.

## 9. Citation, license and Zenodo

Paper title, author list, license and DOI were not supplied for this refactor. `CITATION.cff.example` and `.zenodo.json.example` are templates only. Complete them with verified metadata and obtain author approval for a code license before public release. Link a reviewed GitHub release to Zenodo to obtain the actual archive DOI. No DOI has been generated and nothing has been published by this delivery.
