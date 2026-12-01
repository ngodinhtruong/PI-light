"""Dense Backbones: model. Refactored from the supplied notebooks."""

from .config import BertConfig, BertModel, accuracy_score, f1_score, nn, np, pd, precision_recall_fscore_support, time, torch
from . import config as _cfg
from . import loaders as _m_loaders

class DenseOriginalBERT(nn.Module):
    def __init__(self,model_name=None,backbone=None):
        super().__init__()
        if backbone is None:
            model_name=model_name or _cfg.MODEL_NAME
            config=BertConfig.from_pretrained(model_name)
            backbone=BertModel.from_pretrained(model_name,config=config)
        self.backbone=backbone; h=int(backbone.config.hidden_size)
        self.hidden_size=h; self.num_layers=len(backbone.encoder.layer)
        self.intermediate_size=int(backbone.config.intermediate_size)
        self.classifier=nn.Sequential(nn.Dropout(.2),nn.Linear(h,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,_cfg.NUM_CLASSES))
        assert sum(p.numel() for p in self.classifier.parameters())==h*256+256+256*_cfg.NUM_CLASSES+_cfg.NUM_CLASSES
    def forward(self,input_ids,attention_mask,token_type_ids=None):
        # Let Hugging Face BERT build the attention mask for the selected backend
        # (SDPA/eager). All encoder layers execute; no routing or PI features.
        outputs=self.backbone(input_ids=input_ids,attention_mask=attention_mask,
                              token_type_ids=token_type_ids,return_dict=True)
        return self.classifier(outputs.last_hidden_state[:,0,:])

def module_flops(seq_len,h,inter):
    # Identical estimator used by PI-Light: Attention + FFN; excludes embeddings/head.
    return 4.0*seq_len*h*h+2.0*seq_len*seq_len*h, 2.0*seq_len*h*inter

def dense_reference_flops(model,texts,tok):
    enc=tok(list(map(str,texts)),truncation=True,max_length=_cfg.MAX_LEN,padding=False)['input_ids']
    arr=[model.num_layers*sum(module_flops(len(ids),model.hidden_size,model.intermediate_size)) for ids in enc]
    return {'estimated_dense_attn_ffn_flops_mean':float(np.mean(arr)),'estimated_dense_attn_ffn_flops_total':float(np.sum(arr)),
            'estimated_dense_attn_ffn_flops_per_sample_million':float(np.mean(arr)/1e6),
            'original_vocab_size':len(tok),'transformer_flops_ratio':1.0,'flops_reduction_pct':0.0}

def metrics(y,pred):
    y=np.asarray(y,dtype=int); pred=np.asarray(pred,dtype=int)
    precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=np.arange(_cfg.NUM_CLASSES),zero_division=0)
    out={'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(np.mean(f1)),
         'weighted_f1':float(np.average(f1,weights=support)),'micro_f1':float(f1_score(y,pred,average='micro',zero_division=0)),
         'macro_precision':float(np.mean(precision)),'macro_recall':float(np.mean(recall))}
    for i,n in enumerate(('neg','neu','pos')):
        out[f'precision_{n}']=float(precision[i]); out[f'recall_{n}']=float(recall[i]); out[f'f1_{n}']=float(f1[i]); out[f'support_{n}']=int(support[i])
    return out

@torch.no_grad()
def evaluate_dense(model,loader,return_predictions=False):
    model.eval(); ys=[]; preds=[]; probs=[]
    for batch in loader:
        with torch.autocast('cuda',dtype=torch.float16,enabled=_cfg.AMP_ENABLED and _cfg.DEVICE.type=='cuda'):
            logits=model(**_m_loaders.batch_inputs(batch))
        ys.extend(batch['labels'].tolist()); preds.extend(logits.argmax(-1).cpu().tolist())
        if return_predictions: probs.extend(torch.softmax(logits.float(),dim=-1).cpu().numpy().tolist())
    out=metrics(ys,preds)
    return (out,pd.DataFrame({'y_true':ys,'y_pred':preds,'p_negative':[p[0] for p in probs],'p_neutral':[p[1] for p in probs],
                'p_positive':[p[2] for p in probs]})) if return_predictions else out

@torch.no_grad()
def benchmark_dense(model,loader,max_samples=_cfg.LATENCY_SAMPLES):
    if _cfg.DEVICE.type!='cuda': return float('nan'),float('nan')
    model.eval(); batches=[]
    for b in loader:
        batches.append(b)
        if len(batches)>=max_samples:break
    if not batches:return float('nan'),float('nan')
    for b in batches[:10]:
        with torch.autocast('cuda',dtype=torch.float16,enabled=_cfg.AMP_ENABLED): _=model(**_m_loaders.batch_inputs(b))
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0=time.perf_counter()
    for b in batches:
        with torch.autocast('cuda',dtype=torch.float16,enabled=_cfg.AMP_ENABLED): _=model(**_m_loaders.batch_inputs(b))
    torch.cuda.synchronize()
    return float((time.perf_counter()-t0)*1000/len(batches)),float(torch.cuda.max_memory_allocated()/1024**2)
