# Source mapping and reproducibility limits

The four original files are retained as **source-only** notebooks in `notebooks/`; their executed outputs were cleared. `source_manifest.json` records original filenames and file checksums.

| Notebook | Source cells (0-based) | Python modules |
| --- | --- | --- |
| PI-Light adaptive FLOPs FP32 | 1–3 | `src/pi_light/config.py`, `src/common/data.py`, `src/pi_light/data.py` |
| | 4–5 | `features.py` |
| | 6–8 | `loaders.py`, `model.py`, `budget.py`, `evaluation.py`, `training.py` |
| | 9–13 | `vocabulary.py`, `compact.py`, `stages.py` |
| | 14–15 | `runner.py` |
| Recent efficient baselines | 1–4 | `src/recent_baselines/config.py`, shared data, `common.py`, `dense.py` |
| | 5–9 | `ceebert.py`, `apt.py`, `ig_pruning.py`, `pickybpe.py`, `bert_compat.py` (final patch cell overrides merged directly) |
| | 10–11 | `runner.py` |
| AD-TP / SkipGPT | 1–5 | `src/adaptive_baselines/config.py`, shared data, `data.py`, `loaders.py`, `common.py`, `teacher.py` |
| | 6–8 | `adtp_supervision.py`, `adtp.py`, `skipgpt.py` |
| | 9–12 | `runner.py` |
| Dense five-backbone reference | 2, 4–5, 7 | `src/dense_backbones/config.py`, shared data/backbones, `data.py`, `loaders.py` |
| | 9, 11, 13, 15, 17 | `model.py`, `training.py`, `runner.py` and shared tokenizer recovery |

## What was kept

- Frozen PI v3.1 40-dimensional ontology, negation and directional pairing logic; PI-protected token scoring; K=4000 compact WordPiece embedding; FP32 FLOPs arithmetic and zero-evidence fallback; both original optimization stages; original metrics, checkpoints and budget modes.
- Original six BERT-Mini **adaptations**, including the latest CeeBERT/APT/IG/PickyBPE compatibility patch and SkipGPT LoRA device/dtype correction. AD-TP/SkipGPT remain FP32; recent baseline and PI-Light/Dense retain their own source precision choices.
- Dense independent architecture and MLP classifier, both training phases, FinBERT checkpoint-specific vocabulary, existing dataset splitting and validation-based checkpoint selection. Dense recovery notebook originally selected FinBERT alone; this CLI exposes all five listed backbones.

## Deliberate changes and unresolved items

1. Notebook-global variables are made explicit via family configuration modules and each job executes in a separate process. Model and tokenizer initialization occurs in runners rather than during import. The common data implementation consolidates equivalent loader logic; local dataset directories and split fingerprints were added. No automatic `pip install` runs inside source modules.
2. **Cross-backbone PI-Light is an extension, not a byte-for-byte conversion of the cross-backbone notebooks**. Only the BERT-Mini PI-Light notebook and a five-backbone Dense notebook were supplied. The method's hidden size, intermediate size and layer count are derived from the selected BERT config. FinBERT uses its own `vocab.txt` and compact IDs are checked against embedding rows. `effective128` introduces gradient accumulation for small microbatches, following the Dense notebook's protocol. With accumulation=1, the training update matches the source PI-Light loop. Vocabulary saliency still aggregates microbatch gradient norms, which may differ from full-batch saliency for larger backbones. `per_backbone` uses the alternative notebook batch sizes, with no accumulation. Run the desired protocol and compare with original data before attributing results to the manuscript. The referenced PI-Light 2x2 ablation notebooks were not supplied, so their distinct experiments are not reconstructed here; the three supplied budget modes are implemented.
3. The Dense two-stage training continuation is a duration control, not the PI-Light method or a second baseline architecture. `full_bert_mini` from the recent baseline notebook uses a different classifier/training reference; do not merge it into the Dense MLP backbone table.
4. Source defaults: PI-Light/Dense three datasets; recent/adaptive baselines four datasets. PI-Light optionally supports SEntFiN from its source loader; Dense intentionally excludes it. External methods are only ported to BERT-Mini in the supplied code. Do not present adapted baselines as exact reproduction of the original native architectures. Deputy is deliberately excluded by the source notebook.
5. Job folders are newly namespaced by selection and protocol. The CLI defaults to reusing checkpoints in its isolated output namespace; `--force-retrain` explicitly rebuilds them. Previous notebook checkpoints produced with FP16 FLOPs must not be imported. The adaptive notebook's automatic ZIP of all outputs was removed to avoid publishing data/checkpoints by default. The PickyBPE external clone remains an external dependency; record its exact Git commit and any dependencies before the final release.
6. Requirements are a proposed Python/Transformers 4.x environment, not a captured source lockfile. Use the environment and revisions actually used for paper experiments, capture `pip freeze`, and run all model/algorithm preflights. No pretrained models, datasets or CUDA training were available during this refactor; full numerical equivalence and GPU compatibility are **not established**.

## Release checklist

- Run the offline tests, then real-checkpoint preflights and representative one-seed runs, then the intended complete grid.
- Confirm data fingerprints, backbone-specific batch protocol, seeds, class distributions and the actual precision used. Capture exact model/dataset revisions and the PickyBPE commit.
- Review tables against original notebook outputs before using them in the manuscript.
- Select a code license with the authors, complete `CITATION.cff.example` and `.zenodo.json.example` with actual paper metadata, and remove `.example` only after verification.
- Push the reviewed repository to GitHub. Connect the repository to Zenodo, publish a versioned GitHub release, verify the Zenodo archive and DOI, and add the real DOI to README/paper. No GitHub repository or Zenodo DOI has been created by this refactor.
