"""Pi Light: vocabulary. Refactored from the supplied notebooks."""

from .config import np, torch
from . import budget as _m_budget
from . import config as _cfg
from . import features as _m_features
from . import loaders as _m_loaders
from . import model as _m_model

def token_counts(texts):
    enc=_cfg.tokenizer(
        list(map(str,texts)),
        add_special_tokens=False,truncation=True,max_length=_cfg.MAX_LEN
    )
    ids=[np.asarray(x,dtype=np.int64) for x in enc["input_ids"]]
    if not ids or sum(len(x) for x in ids)==0:
        return np.zeros(_cfg.VOCAB_SIZE,dtype=np.float64)
    return np.bincount(np.concatenate(ids),minlength=_cfg.VOCAB_SIZE).astype(np.float64)

def get_pi_token_ids():
    terms=set(_m_features.ONTOLOGY_TERM_MAP.keys())
    terms.update(_m_features.DIRECTION_MAP.keys())
    terms.update(_m_features.UNCERTAINTY_MAP.keys())
    terms.update(_m_features.SPECIAL_EVENT_V31.keys())

    ids=set()
    for term in terms:
        ids.update(_cfg.tokenizer.encode(term,add_special_tokens=False))
    return {int(x) for x in ids if 0<=int(x)<_cfg.VOCAB_SIZE}

def norm_log(x):
    x=np.log1p(np.asarray(x,dtype=np.float64))
    return x/x.max() if x.max()>0 else x

def compute_embedding_saliency(seed):
    model=_m_model.AdaptivePruningBERT().to(_cfg.DEVICE)
    model.load_state_dict(_cfg.safe_load(_cfg.OUTPUT_DIR/f"base_seed{seed}_{_cfg.BUDGET_MODE}_pi40.pt"))
    model.eval()

    for p in model.parameters():
        p.requires_grad_(False)

    emb=model.backbone.embeddings.word_embeddings
    emb.weight.requires_grad_(True)

    loader=_m_loaders.make_loader(
        _cfg.split["train"]["text"],_cfg.split["train"]["y"],_cfg.tokenizer,_cfg.pi["train"],
        _cfg.BATCH_SIZE,False
    )
    criterion=_m_loaders.make_criterion(_cfg.split["train"]["y"])
    sal=torch.zeros(_cfg.VOCAB_SIZE,dtype=torch.float64)

    for batch in loader:
        model.zero_grad(set_to_none=True)
        y=batch["labels"].to(_cfg.DEVICE)

        with torch.autocast("cuda",dtype=torch.float16,enabled=_cfg.DEVICE.type=="cuda"):
            logits=model(**_m_budget.batch_inputs(batch),temperature=_cfg.TEMP_END,hard_skip=False)
            loss=criterion(logits,y)

        loss.backward()
        used=batch["input_ids"].unique().to(_cfg.DEVICE)
        sal[used.cpu()]+=emb.weight.grad[used].float().norm(dim=1).detach().cpu().double()

    del model,loader,criterion
    _cfg.cleanup_cuda()
    return sal.numpy()

def build_vocab_score(seed):
    pass  # runtime state is held in config

    if _cfg.TRAIN_TOKEN_COUNTS is None:
        _cfg.TRAIN_TOKEN_COUNTS=token_counts(_cfg.split["train"]["text"])

    freq=norm_log(_cfg.TRAIN_TOKEN_COUNTS)
    sal=norm_log(compute_embedding_saliency(seed))

    pi_score=np.zeros(_cfg.VOCAB_SIZE,dtype=np.float64)
    pi_score[list(_cfg.PI_TOKEN_IDS)]=1.0

    # Giữ nguyên formula của notebook gốc.
    score=_cfg.W_FREQ*freq+_cfg.W_SALIENCY*sal+_cfg.W_PI*pi_score
    score[list(_cfg.FORCED_IDS)]=score.max()+1.0
    return score

def select_vocab(score,budget=_cfg.VOCAB_BUDGET):
    if budget<len(_cfg.FORCED_IDS):
        raise ValueError(
            f"K={budget} < forced={len(_cfg.FORCED_IDS)}. "
            "Hãy tăng VOCAB_BUDGET nếu ontology bảo vệ quá nhiều token."
        )

    remain=np.array(
        [i for i in range(_cfg.VOCAB_SIZE) if i not in _cfg.FORCED_IDS],
        dtype=np.int64
    )
    order=remain[np.argsort(score[remain])[::-1]]
    keep=np.array(
        sorted(list(_cfg.FORCED_IDS)+order[:budget-len(_cfg.FORCED_IDS)].tolist()),
        dtype=np.int64
    )
    return keep
def initialize_vocabulary():
    pass  # runtime state is held in config
    _cfg.VOCAB_SIZE=len(_cfg.tokenizer)
    _cfg.ORIG_ID_TO_TOKEN=_cfg.tokenizer.convert_ids_to_tokens(list(range(_cfg.VOCAB_SIZE)))
    _cfg.PI_TOKEN_IDS=get_pi_token_ids()

    _cfg.SPECIAL_IDS={
        x for x in [
            _cfg.tokenizer.pad_token_id,_cfg.tokenizer.unk_token_id,_cfg.tokenizer.cls_token_id,
            _cfg.tokenizer.sep_token_id,_cfg.tokenizer.mask_token_id
        ] if x is not None
    }

    # Giữ đúng logic notebook gốc.
    _cfg.ATOMIC_IDS=set()
    for i,tok in enumerate(_cfg.ORIG_ID_TO_TOKEN):
        core=tok[2:] if tok.startswith("##") else tok
        if len(core)==1 and not core.isspace():
            _cfg.ATOMIC_IDS.add(i)

    _cfg.FORCED_IDS=_cfg.SPECIAL_IDS|_cfg.PI_TOKEN_IDS|_cfg.ATOMIC_IDS
    print("Original vocab:",_cfg.VOCAB_SIZE)
    print("PI v3.1 protected:",len(_cfg.PI_TOKEN_IDS))
    print("Atomic protected:",len(_cfg.ATOMIC_IDS))
    print("Forced total:",len(_cfg.FORCED_IDS))
    print("Compact vocab:",_cfg.VOCAB_BUDGET)
