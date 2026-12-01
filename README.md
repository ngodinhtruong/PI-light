# PI-Light

PI-Light is a lightweight framework for financial sentiment classification using PI-guided adaptive computation and compact vocabulary learning.

## Repository Structure

```text
PI-light/
├── main.py          # Run experiments
├── requirements.txt
├── configs/         # Experiment settings
├── src/             # Model implementations
├── experiments/     # Experiment scripts
├── data/            # Dataset information
├── results/         # Experimental results
├── scripts/         # Result collection
├── notebooks/       # Original notebooks
├── tests/           # Unit tests
└── docs/            # Additional documentation
```

## Installation

```bash
pip install -r requirements.txt
```

## Datasets

- [Financial PhraseBank (DS100)](https://huggingface.co/datasets/takala/financial_phrasebank)
- [FiQA 2018](https://huggingface.co/datasets/vikrantburman/fiqa-sentiment-classification)
- [Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment)
- [SEntFiN](https://github.com/pyRis/SEntFiN) (baseline experiments)

See [data/README.md](data/README.md) for data preparation and split details.

## Experiments

Supported backbones: BERT-Tiny, BERT-Mini, BERT-Small, BERT-Medium, and FinBERT-Pretrain.

```bash
# PI-Light on all backbones
python main.py --experiment pi_light --backbone all

# Independent dense backbones
python main.py --experiment dense --backbone all

# Baselines: CeeBERT, APT, IG-Pruning, PickyBPE, AD-TP, SkipGPT
python main.py --experiment baselines

# Run all experiments
python main.py --experiment all --backbone all
```

Results are saved in `results/`. To aggregate completed experiments:

```bash
python scripts/collect_results.py --results-root results
```

## Notes

The baseline methods are adapted to BERT-Mini. Cross-backbone PI-Light extensions have not yet been verified through full GPU experiments.
