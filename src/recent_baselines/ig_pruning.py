"""Recent Baselines: ig pruning. Refactored from the supplied notebooks."""

from .config import DataLoader, KMeans, np, pd, torch
from . import bert_compat as _m_bert_compat
from . import common as _m_common
from . import config as _cfg
from . import dense as _m_dense

class MaskedLayerBertMini(_m_dense.BertMiniClassifier):
    def forward_masked(
        self,
        input_ids,
        attention_mask,
        token_type_ids=None,
        layer_mask=None
    ):
        if layer_mask is None:
            return self.forward(
                input_ids,
                attention_mask,
                token_type_ids
            )

        h = self.backbone.embeddings(
            input_ids=input_ids,
            token_type_ids=token_type_ids
        )

        ext = _m_bert_compat._make_ext_mask(
            attention_mask,
            h.dtype
        )

        for li, layer in enumerate(
            self.backbone.encoder.layer
        ):
            if bool(layer_mask[li]):
                h = _m_bert_compat._run_bert_layer(
                    layer,
                    h,
                    ext
                )

        return self.classifier(
            self.dropout(h[:, 0, :])
        )
@torch.no_grad()
def cheap_semantic_vectors(model,texts,batch_size=128):
    # Mean pretrained word-embedding vectors only: cheap router representation, no encoder layers.
    ids,masks,tt=_m_common.encode_original(texts); loader=DataLoader(_m_common.EncodedDataset(ids,masks,np.zeros(len(ids)),tt),batch_size=batch_size,shuffle=False,collate_fn=_m_common.PadCollator(tokenizer=_cfg.ORIG_TOKENIZER))
    model.eval(); vecs=[]
    emb=model.backbone.embeddings.word_embeddings
    for b in loader:
        x=b["input_ids"].to(_cfg.DEVICE); m=b["attention_mask"].to(_cfg.DEVICE).float().unsqueeze(-1)
        e=emb(x); v=(e*m).sum(1)/m.sum(1).clamp_min(1.0); vecs.append(v.cpu().numpy())
    return np.concatenate(vecs,0)

@torch.no_grad()
def eval_masked(model,loader,mask,return_predictions=False):
    model.eval(); ys=[]; ps=[]; probs=[]
    for b in loader:
        with torch.autocast("cuda",dtype=torch.float16,enabled=_cfg.DEVICE.type=="cuda"):
            z=model.forward_masked(**_m_common.batch_inputs(b),layer_mask=mask)
        pr=torch.softmax(z,1); pred=z.argmax(1); ys.extend(b["labels"].numpy()); ps.extend(pred.cpu().numpy()); probs.extend(pr.cpu().numpy())
    out=_m_common.metric_dict(ys,ps); r=float(np.mean(mask)); out.update({"active_ratio":r,"attn_active_ratio":r,"ffn_active_ratio":r,
        "flops_ratio_vs_original_full":r,"flops_reduction_vs_original_full_pct":100*(1-r)})
    if return_predictions: return out,np.asarray(ys),np.asarray(ps),np.asarray(probs)
    return out

def discover_ig_masks(model,val_loader,val_texts):
    L=len(model.backbone.encoder.layer); full_mask=[1]*L
    full=eval_masked(model,val_loader,full_mask)["macro_f1"]
    importance=[]
    for li in range(L):
        mask=[1]*L; mask[li]=0; f1=eval_masked(model,val_loader,mask)["macro_f1"]; importance.append((full-f1,li))
    order=[li for _,li in sorted(importance,reverse=True)]
    candidates=[]
    for k in sorted(set([x for x in _cfg.IG_KEEP_COUNTS if 1<=x<=L])):
        keep=set(order[:k]); candidates.append([1 if i in keep else 0 for i in range(L)])
    if full_mask not in candidates: candidates.append(full_mask)

    V=cheap_semantic_vectors(model,val_texts)
    ncl=min(_cfg.IG_NUM_CLUSTERS,max(1,len(V)))
    km=KMeans(n_clusters=ncl,random_state=_cfg.SEED,n_init=10).fit(V)
    labels=km.labels_; val_df=_cfg.split["val"]["df"].reset_index(drop=True)
    cluster_masks={}; rows=[]
    for c in range(ncl):
        idx=np.where(labels==c)[0]
        if len(idx)==0: cluster_masks[c]=full_mask; continue
        # Build a tiny loader only for this cluster from original tokenization.
        sub=_m_common.make_original_loader(_cfg.split["val"]["text"][idx],_cfg.split["val"]["y"][idx],1,False)
        cand_rows=[]
        for mask in candidates:
            m=eval_masked(model,sub,mask); score=m["macro_f1"]-_cfg.IG_COST_WEIGHT*m["flops_ratio_vs_original_full"]
            cand_rows.append((score,m["macro_f1"],mask,m["flops_ratio_vs_original_full"]))
        best=max(cand_rows,key=lambda x:(x[0],x[1])); cluster_masks[c]=best[2]
        rows.append({"cluster":c,"n_val":len(idx),"mask":"".join(map(str,best[2])),"val_macro_f1":best[1],"flops_ratio":best[3],"selection_score":best[0]})
    meta={"centers":km.cluster_centers_.tolist(),"cluster_masks":{str(k):v for k,v in cluster_masks.items()},"importance_order":order,"candidate_masks":candidates}
    return meta,pd.DataFrame(rows)

@torch.no_grad()
def eval_ig_dynamic(model,loader,texts,meta,return_predictions=False):
    centers=np.asarray(meta["centers"],dtype=np.float32); V=cheap_semantic_vectors(model,texts)
    clusters=((V[:,None,:]-centers[None,:,:])**2).sum(-1).argmin(1)
    model.eval(); ys=[]; ps=[]; probs=[]; ratios=[]; masks_used=[]
    for i,b in enumerate(loader):
        mask=meta["cluster_masks"][str(int(clusters[i]))]
        with torch.autocast("cuda",dtype=torch.float16,enabled=_cfg.DEVICE.type=="cuda"):
            z=model.forward_masked(**_m_common.batch_inputs(b),layer_mask=mask)
        pr=torch.softmax(z,1); pred=z.argmax(1); ys.extend(b["labels"].numpy()); ps.extend(pred.cpu().numpy()); probs.extend(pr.cpu().numpy())
        ratios.append(np.mean(mask)); masks_used.append("".join(map(str,mask)))
    out=_m_common.metric_dict(ys,ps); r=float(np.mean(ratios)); out.update({"active_ratio":r,"attn_active_ratio":r,"ffn_active_ratio":r,
        "flops_ratio_vs_original_full":r,"flops_reduction_vs_original_full_pct":100*(1-r),"unique_masks":len(set(masks_used))})
    if return_predictions: return out,np.asarray(ys),np.asarray(ps),np.asarray(probs),np.asarray(masks_used)
    return out
