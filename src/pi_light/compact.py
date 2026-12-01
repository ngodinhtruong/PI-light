"""Pi Light: compact. Refactored from the supplied notebooks."""

from .config import BertTokenizer, BertTokenizerFast, DataLoader, Dataset, nn, np, torch
from . import budget as _m_budget
from . import config as _cfg
from . import loaders as _m_loaders
from . import model as _m_model

# Mục 11 – Compact WordPiece tokenizer + compact embedding thật

def build_compact_tokenizer(seed,keep_ids):
    d=_cfg.OUTPUT_DIR/f"wordpiece_seed{seed}_k{_cfg.VOCAB_BUDGET}"
    d.mkdir(parents=True,exist_ok=True)

    vocab_path=d/"vocab.txt"
    tokens=[_cfg.ORIG_ID_TO_TOKEN[int(i)] for i in keep_ids]
    vocab_path.write_text("\n".join(tokens)+"\n",encoding="utf-8")

    try:
        tok=BertTokenizerFast.from_pretrained(str(d),do_lower_case=True,local_files_only=True)
    except Exception:
        tok=BertTokenizer.from_pretrained(str(d),do_lower_case=True,local_files_only=True)

    if len(tok)!=len(keep_ids) or any(tok.convert_tokens_to_ids(t)!=i for i,t in enumerate(tokens)):
        tok=BertTokenizer(
            vocab_file=str(vocab_path),do_lower_case=True,
            unk_token="[UNK]",sep_token="[SEP]",pad_token="[PAD]",
            cls_token="[CLS]",mask_token="[MASK]"
        )

    if len(tok)!=len(keep_ids) or any(tok.convert_tokens_to_ids(t)!=i for i,t in enumerate(tokens)):
        raise RuntimeError("Compact tokenizer ID mapping does not match selected embedding rows")

    return tok

def tokenization_stats(compact_tok,texts):
    texts=list(map(str,texts))
    original=_cfg.tokenizer(texts,add_special_tokens=False,truncation=False)["input_ids"]
    compact=compact_tok(texts,add_special_tokens=False,truncation=False)["input_ids"]

    n_original=sum(map(len,original))
    n_compact=sum(map(len,compact))
    n_unk=sum(sum(int(x==compact_tok.unk_token_id) for x in row) for row in compact)

    return {
        "unk_pct":100*n_unk/max(n_compact,1),
        "length_ratio":n_compact/max(n_original,1),
        "over_max_compact":float(np.mean([len(x)+2>_cfg.MAX_LEN for x in compact]))
    }

class CompactWordPieceDataset(Dataset):
    def __init__(self,texts,labels,compact_tok,pi_features,max_len=_cfg.MAX_LEN):
        enc=compact_tok(list(map(str,texts)),truncation=True,max_length=max_len,padding=False)
        self.ids=enc["input_ids"]
        self.mask=enc["attention_mask"]
        self.tt=enc.get("token_type_ids")
        self.y=np.asarray(labels,dtype=np.int64)
        self.pi=np.asarray(pi_features,dtype=np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self,i):
        x={
            "input_ids":self.ids[i],
            "attention_mask":self.mask[i],
            "pi_features":self.pi[i],
            "label":int(self.y[i])
        }
        if self.tt is not None:
            x["token_type_ids"]=self.tt[i]
        return x

def make_wp_loader(texts,labels,pi_features,compact_tok,batch_size,shuffle):
    ds=CompactWordPieceDataset(texts,labels,compact_tok,pi_features)
    return DataLoader(
        ds,batch_size=batch_size,shuffle=shuffle,num_workers=_cfg.NUM_WORKERS,pin_memory=False,
        collate_fn=_m_loaders.CompareCollator(compact_tok)
    )

def make_wp_loaders(compact_tok):
    return {
        "train":make_wp_loader(_cfg.split["train"]["text"],_cfg.split["train"]["y"],_cfg.pi["train"],compact_tok,_cfg.BATCH_SIZE,True),
        "val":make_wp_loader(_cfg.split["val"]["text"],_cfg.split["val"]["y"],_cfg.pi["val"],compact_tok,1,False),
        "test":make_wp_loader(_cfg.split["test"]["text"],_cfg.split["test"]["y"],_cfg.pi["test"],compact_tok,1,False),
        "latency":make_wp_loader(_cfg.split["test"]["text"],_cfg.split["test"]["y"],_cfg.pi["test"],compact_tok,1,False)
    }

def build_compact_model(seed,keep_ids,compact_tok):
    model=_m_model.AdaptivePruningBERT()
    model.load_state_dict(_cfg.safe_load(_cfg.OUTPUT_DIR/f"base_seed{seed}_{_cfg.BUDGET_MODE}_pi40.pt"))

    model.full_params_m=_cfg.params_m(model)
    old=model.backbone.embeddings.word_embeddings

    new=nn.Embedding(
        len(keep_ids),old.embedding_dim,padding_idx=compact_tok.pad_token_id
    )
    with torch.no_grad():
        new.weight.copy_(old.weight[torch.tensor(keep_ids,dtype=torch.long)])

    model.backbone.embeddings.word_embeddings=new
    model.backbone.config.vocab_size=len(keep_ids)
    return model

@torch.no_grad()
def evaluate_compact_vs_original_full(model,compact_loader,original_texts):
    # Tính FLOPs active của compact model so với BERT-Mini full dùng tokenizer gốc trên cùng câu.
    model.eval()
    ratios=[]

    original_enc=_cfg.tokenizer(
        list(map(str,original_texts)),truncation=True,max_length=_cfg.MAX_LEN,padding=False
    )["input_ids"]

    for i,batch in enumerate(compact_loader):
        with torch.autocast("cuda",dtype=torch.float16,enabled=_cfg.DEVICE.type=="cuda"):
            _,_,hard=model(
                **_m_budget.batch_inputs(batch),temperature=_cfg.TEMP_END,
                threshold=_cfg.HARD_THRESHOLD,hard_skip=True,return_route=True
            )

        gates=hard[0].detach().float().cpu().numpy()
        n_compact=int(batch["attention_mask"][0].sum().item())
        n_original=len(original_enc[i])

        ca,cf=_m_budget.module_flops(n_compact,model.hidden_size,model.intermediate_size)
        oa,of=_m_budget.module_flops(n_original,model.hidden_size,model.intermediate_size)

        active=gates[:,0].sum()*ca+gates[:,1].sum()*cf
        original_full=model.num_layers*(oa+of)
        ratios.append(float(active/max(original_full,1e-12)))

    ratio=float(np.mean(ratios))
    return ratio,(1-ratio)*100
