# Data availability and preprocessing

Raw datasets are **not redistributed** in this repository. The common loader is `src/common/data.py`. It retains the preprocessing, source priority and split seed (42) from the supplied notebooks. The following are source links explicitly used in those notebooks; this delivery does not claim a verified DOI or immutable dataset revision.

| Key | Dataset | Access link / notebook source | Protocol |
| --- | --- | --- | --- |
| `ds100` | Financial PhraseBank, 100% annotator agreement | [Financial PhraseBank repository](https://huggingface.co/datasets/takala/financial_phrasebank); [ZIP](https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/data/FinancialPhraseBank-v1.0.zip) | `Sentences_AllAgree.txt`, Latin-1, split `sentence@label`; stratified 90/5/5 |
| `fiqa2018` | FiQA 2018 sentiment classification | [First mirror](https://huggingface.co/datasets/vikrantburman/fiqa-sentiment-classification), [second mirror](https://huggingface.co/datasets/ArtGarfunkel/fiqa-sentiment-classification), [TheFinAI](https://huggingface.co/datasets/TheFinAI/fiqa-sentiment-classification) | Retains supplied train/validation/test splits; target-aware text; score < -0.2 negative, score > 0.2 positive, otherwise neutral |
| `twitterfin` | Twitter Financial News Sentiment | [Hugging Face](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) | Original validation split becomes held-out test; stratified 90/10 split of original train into train/validation |
| `sentfin` | SEntFiN 1.0 | [Source repository](https://github.com/pyRis/SEntFiN), [CSV](https://raw.githubusercontent.com/pyRis/SEntFiN/main/SEntFiN.csv) | Parses entity-level decisions; grouped 90/5/5 split by headline ID to prevent entity variants crossing splits |

All labels use `negative=0`, `neutral=1`, `positive=2`. FiQA and SEntFiN use `Target: <target>. Text: <text>` when the target is present. Training labels alone determine class weights. PI-Light vocabulary frequency and saliency use training data; test data is held out for evaluation.

## Local data and downloads

- Put `Sentences_AllAgree.txt` under `data/` (or pass `--data-dir /absolute/path`). The loader also checks the original Kaggle input paths and otherwise downloads the PhraseBank archive.
- Put `SEntFiN.csv` directly in `data/` or a recognized Kaggle input path; otherwise it downloads the source CSV.
- FiQA and Twitter datasets use the Hugging Face `datasets` cache and need Internet on the first run.
- Check all dataset licenses/access conditions before sharing data or per-example prediction CSVs.

Each dataset activation writes `data_manifest.json` recording the selected source, class counts and a SHA-256 fingerprint of the ordered text/label pairs for each split. The loader refuses to reuse an existing output directory if the split changes. For a final published release, preserve the original dataset snapshots or their permitted version identifiers/checksums, and add verified article/dataset DOI references to the manuscript. The split hashes identify content used in this run; they do not themselves provide a download link or a DOI.
