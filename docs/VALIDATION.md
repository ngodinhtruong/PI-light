# Validation performed during the refactor

- All generated Python source files compiled successfully.
- CLI `--dry-run` planned 17 distinct jobs for the full experiment/backbone grid.
- Actual local pytest run: 5 passed, 1 skipped (Transformer-dependent test module skipped because `transformers` was not installed).
- An additional offline import/algorithm test run used a temporary fail-on-use stub for Transformers import only, not a model implementation: 4 passed, 1 deselected. These checks exercised real NumPy/PyTorch PI feature generation, FP32 FLOPs gradients, AD-TP target shapes, CPU LoRA initialization/gradients, and the source-module import graph. The stub is **not included** in the repository.
- A dependency installation attempt could not obtain Transformers in the sandbox. No GPU, pretrained checkpoint, external dataset, or PickyBPE external repository was available for end-to-end training. The tiny random Hugging Face BERT test and all actual experiment runs remain unverified.
- No new research metrics were generated. Review real run results against the original notebook executions before using this refactor as the paper's final code release.
