"""Backbone registry and FinBERT WordPiece recovery from the dense notebook."""
import inspect
import math

BACKBONES={
    'bert_tiny':{'model':'prajjwal1/bert-tiny','tokenizer':'bert-base-uncased','microbatch':128,'kaggle_batch':128},
    'bert_mini':{'model':'prajjwal1/bert-mini','tokenizer':'bert-base-uncased','microbatch':128,'kaggle_batch':64},
    'bert_small':{'model':'prajjwal1/bert-small','tokenizer':'bert-base-uncased','microbatch':32,'kaggle_batch':24},
    'bert_medium':{'model':'prajjwal1/bert-medium','tokenizer':'bert-base-uncased','microbatch':16,'kaggle_batch':12},
    'finbert_pretrain':{'model':'yiyanghkust/finbert-pretrain','tokenizer':'yiyanghkust/finbert-pretrain','microbatch':8,'kaggle_batch':8}
}

def batch_settings(key, protocol):
    cfg = BACKBONES[key]
    if protocol == "effective128":
        batch = int(cfg["microbatch"])
        return batch, max(1, math.ceil(128 / batch))
    if protocol == "per_backbone":
        return int(cfg["kaggle_batch"]), 1
    raise ValueError(protocol)

def load_backbone_tokenizer(name, backbone_key, expected_vocab_size):
    from transformers import AutoTokenizer
    if backbone_key!='finbert_pretrain': return AutoTokenizer.from_pretrained(name,use_fast=True)
    # The original yiyanghkust/finbert-pretrain repo provides vocab.txt but no tokenizer.json.
    # Avoid AutoTokenizer fast-backend inference; use *its own* 30,873-token WordPiece vocab.
    from huggingface_hub import hf_hub_download
    from transformers import BertTokenizer
    vocab_path=hf_hub_download(repo_id=name,filename='vocab.txt')
    with open(vocab_path,encoding='utf-8') as f: words=[line.rstrip('\n\r') for line in f]
    vocab={word:i for i,word in enumerate(words)}
    if len(vocab)!=len(words): raise ValueError('FinBERT vocab.txt contains duplicate tokens')
    if len(vocab)!=int(expected_vocab_size):
        raise ValueError(f'FinBERT vocabulary has {len(vocab)} entries but checkpoint expects {expected_vocab_size}; do not swap in bert-base-uncased')
    # Transformers 4.x uses vocab_file=; Transformers 5.x uses vocab= for BertTokenizer.
    params=inspect.signature(BertTokenizer.__init__).parameters
    tok=BertTokenizer(vocab=vocab,do_lower_case=True) if 'vocab' in params else BertTokenizer(vocab_file=vocab_path,do_lower_case=True)
    for token in ('[PAD]','[UNK]','[CLS]','[SEP]','[MASK]'):
        if token not in vocab or tok.convert_tokens_to_ids(token)!=vocab[token]:
            raise ValueError(f'Tokenizer mismatch at special token {token}')
    if len(tok)!=len(vocab): raise ValueError(f'Tokenizer changed the vocabulary size: {len(tok)} vs {len(vocab)}')
    print(f'FinBERT WordPiece tokenizer OK: {len(tok)} tokens, source vocab.txt, class={type(tok).__name__}')
    return tok


def backbone_tokenizer(key):
    from transformers import BertConfig
    spec = BACKBONES[key]
    config = BertConfig.from_pretrained(spec["model"])
    if config.model_type != "bert":
        raise ValueError(f"Not a BERT backbone: {key}")
    tok = load_backbone_tokenizer(spec["tokenizer"], key, config.vocab_size)
    if len(tok) != config.vocab_size:
        raise ValueError(f"Tokenizer size mismatch: {len(tok)} vs {config.vocab_size}")
    return tok
