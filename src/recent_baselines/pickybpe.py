"""Recent Baselines: pickybpe. Refactored from the supplied notebooks."""

from .config import DataLoader, Path, ast, json, nn, np, subprocess, sys, torch
from . import common as _m_common
from . import config as _cfg
from . import dense as _m_dense

def ensure_picky_repo():
    repo=_cfg.clone_repo(_cfg.PICKY_REPO,_cfg.REPO_DIR/"picky_bpe")
    return repo

def train_picky_tokenizer(train_texts,out_dir):
    out_dir=Path(out_dir); out_dir.mkdir(parents=True,exist_ok=True); repo=ensure_picky_repo()
    corpus=out_dir/"picky_train.txt"; model_json=out_dir/"picky_model.json"
    if _cfg.FORCE_RETRAIN or not model_json.exists():
        with open(corpus,"w",encoding="utf-8") as f:
            for t in train_texts: f.write(str(t).replace("\n"," ")+"\n")
        cmd=[sys.executable,str(repo/"bpe_trainer.py"),"--input_file",str(corpus),"--model_file",str(model_json),
             "--vocab_size",str(_cfg.PICKY_VOCAB_SIZE),"--threshold",str(_cfg.PICKY_IOS_THRESHOLD)]
        _cfg.append_log("PickyBPE train cmd: "+" ".join(cmd)); subprocess.check_call(cmd,cwd=repo)
    return repo,model_json

def extract_picky_vocab(model_json):
    obj=json.load(open(model_json,encoding="utf-8"))
    cand=None
    if isinstance(obj,dict):
        if isinstance(obj.get("vocab"),dict): cand=obj["vocab"]
        elif isinstance(obj.get("model"),dict) and isinstance(obj["model"].get("vocab"),dict): cand=obj["model"]["vocab"]
        elif isinstance(obj.get("token_to_id"),dict): cand=obj["token_to_id"]
    if cand is None: return None
    if all(isinstance(v,int) for v in cand.values()): return {str(k):int(v) for k,v in cand.items()}
    return None

def build_picky_embedding(model_json,vocab_size):
    # Initialize from BERT-Mini embedding semantics when token strings are recoverable.
    base=_m_dense.BertMiniClassifier(); old=base.backbone.embeddings.word_embeddings.weight.detach().cpu(); h=old.shape[1]
    new=torch.empty((vocab_size,h),dtype=old.dtype); nn.init.normal_(new,mean=0.0,std=float(base.config.initializer_range))
    specials={0:_cfg.ORIG_TOKENIZER.pad_token_id,1:_cfg.ORIG_TOKENIZER.unk_token_id,2:_cfg.ORIG_TOKENIZER.cls_token_id,3:_cfg.ORIG_TOKENIZER.sep_token_id}
    for nid,oid in specials.items():
        if nid<vocab_size and oid is not None: new[nid]=old[oid]
    vocab=extract_picky_vocab(model_json)
    if vocab:
        for tok,nid in vocab.items():
            if nid<4 or nid>=vocab_size: continue
            ids=_cfg.ORIG_TOKENIZER(tok,add_special_tokens=False)["input_ids"]
            ids=[i for i in ids if i is not None and 0<=i<len(old)]
            if ids: new[nid]=old[torch.tensor(ids)].mean(0)
    del base
    return new

def make_picky_loaders(method_dir):
    repo,model_json=train_picky_tokenizer(_cfg.split["train"]["text"],method_dir)
    toks={}
    for part in ["train","val","test"]:
        toks[part]=picky_tokenize_texts(repo,model_json,_cfg.split[part]["text"],method_dir,part)
    def mk(part,batch,shuffle):
        ids=toks[part]; masks=[[1]*len(x) for x in ids]
        return DataLoader(_m_common.EncodedDataset(ids,masks,_cfg.split[part]["y"]),batch_size=batch,shuffle=shuffle,num_workers=_cfg.NUM_WORKERS,collate_fn=_m_common.PadCollator(pad_id=0))
    loaders={"train":mk("train",_cfg.BATCH_SIZE,True),"val":mk("val",1,False),"test":mk("test",1,False),"latency":mk("test",1,False)}
    vmax=max(max(r) if r else 0 for part in toks.values() for r in part)+1
    vocab_size=max(_cfg.PICKY_VOCAB_SIZE,vmax)
    emb=build_picky_embedding(model_json,vocab_size)
    orig_lens=_m_common.original_lengths(_cfg.split["test"]["text"]); new_lens=np.asarray([len(x) for x in toks["test"]])
    stats={"vocab_size":vocab_size,"length_ratio":float(new_lens.mean()/max(orig_lens.mean(),1e-12)),"unk_pct":100*float(sum(sum(t==1 for t in r) for r in toks["test"])/max(sum(map(len,toks["test"])),1)),
           "over_max_compact_pct":100*float(np.mean([len(x)>=_cfg.MAX_LEN for x in toks["test"]])),"new_test_lengths":new_lens,"orig_test_lengths":orig_lens}
    return loaders,emb,stats,model_json
def picky_tokenize_texts(
    repo,
    model_json,
    texts,
    out_dir,
    tag
):
    out_dir = Path(out_dir)

    inp = out_dir / f"{tag}.txt"
    out = out_dir / f"{tag}.ids.txt"

    with open(inp, "w", encoding="utf-8") as f:
        for t in texts:
            f.write(
                str(t).replace("\n", " ") + "\n"
            )

    cmd = [
        sys.executable,
        str(repo / "picky_tokenize.py"),
        "--bpe_model",
        str(model_json),
        "--input_file",
        str(inp),
        "--output_file",
        str(out),
        "--return_type",
        "int"
    ]

    _cfg.append_log(
        "PickyBPE tokenize cmd: "
        + " ".join(cmd)
    )

    subprocess.check_call(
        cmd,
        cwd=repo
    )

    rows = []

    with open(out, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                rows.append([])
                continue

            # support either:
            # 12 15 34
            # or [12, 15, 34]
            if line.startswith("["):
                vals = ast.literal_eval(line)
                vals = [int(x) for x in vals]
            else:
                vals = [
                    int(x)
                    for x in line.replace(",", " ").split()
                ]

            rows.append(vals)

    if len(rows) != len(texts):
        raise RuntimeError(
            f"Picky tokenized rows={len(rows)} "
            f"!= texts={len(texts)}"
        )

    # official defaults:
    # PAD=0 UNK=1 BOS=2 EOS=3
    rows = [
        [2] + r[:max(0, _cfg.MAX_LEN - 2)] + [3]
        for r in rows
    ]

    return rows
