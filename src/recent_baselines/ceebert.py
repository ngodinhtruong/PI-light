"""Recent Baselines: ceebert. Refactored from the supplied notebooks."""

from .config import BertConfig, BertModel, Path, get_linear_schedule_with_warmup, nn, np, pd, time, torch
from . import bert_compat as _m_bert_compat
from . import common as _m_common
from . import config as _cfg
from . import dense as _m_dense

class CeeBertMini(nn.Module):
    def __init__(self):
        super().__init__()
        config = BertConfig.from_pretrained(_cfg.MODEL_NAME)
        self.backbone = BertModel.from_pretrained(_cfg.MODEL_NAME, config=config)
        self.config = config
        self.num_layers = int(config.num_hidden_layers)
        self.hidden_size = int(config.hidden_size)

        self.dropout = nn.Dropout(float(config.hidden_dropout_prob))
        self.exit_heads = nn.ModuleList([
            nn.Linear(self.hidden_size, _cfg.NUM_CLASSES)
            for _ in range(self.num_layers)
        ])

    def _embed(self, input_ids, token_type_ids=None):
        return self.backbone.embeddings(
            input_ids=input_ids,
            token_type_ids=token_type_ids
        )

    def forward_all_exits(
        self,
        input_ids,
        attention_mask,
        token_type_ids=None
    ):
        h = self._embed(input_ids, token_type_ids)
        ext = _m_bert_compat._make_ext_mask(attention_mask, h.dtype)

        exits = []

        for li, layer in enumerate(self.backbone.encoder.layer):
            h = _m_bert_compat._run_bert_layer(layer, h, ext)

            logits = self.exit_heads[li](
                self.dropout(h[:, 0, :])
            )

            exits.append(logits)

        return exits

    @torch.no_grad()
    def forward_early_exit(
        self,
        input_ids,
        attention_mask,
        token_type_ids=None,
        threshold=0.8
    ):
        h = self._embed(input_ids, token_type_ids)
        ext = _m_bert_compat._make_ext_mask(attention_mask, h.dtype)

        last_logits = None

        for li, layer in enumerate(self.backbone.encoder.layer):
            h = _m_bert_compat._run_bert_layer(layer, h, ext)

            last_logits = self.exit_heads[li](
                self.dropout(h[:, 0, :])
            )

            confidence = torch.softmax(
                last_logits.float(),
                dim=-1
            ).max(dim=-1).values

            # val/test loader = batch_size 1
            if (
                li == self.num_layers - 1
                or float(confidence.item()) >= threshold
            ):
                return last_logits, li + 1

        return last_logits, self.num_layers
def train_ceebert(model, train_loader, val_loader, criterion, save_path, history_path):
    if Path(save_path).exists() and not _cfg.FORCE_RETRAIN:
        _cfg.append_log(f"Loading existing CeeBERT checkpoint: {save_path}")
        model.load_state_dict(_cfg.safe_load(save_path))
        return model.to(_cfg.DEVICE)
    model = model.to(_cfg.DEVICE)
    opt = _m_dense.optimizer_for(model)
    steps = max(1, len(train_loader) * _cfg.MAX_EPOCHS)
    sched = get_linear_schedule_with_warmup(opt, max(1, int(0.1 * steps)), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=_cfg.DEVICE.type == "cuda")
    best = -1e9
    bad = 0
    hist = []
    for ep in range(1, _cfg.MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        t0 = time.time()
        for step, batch in enumerate(train_loader, start=1):
            y = batch["labels"].to(_cfg.DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=_cfg.DEVICE.type == "cuda"):
                exits = model.forward_all_exits(**_m_common.batch_inputs(batch))
                # CeeBERT-style multi-exit supervision:
                # every exit classifier receives classification loss.
                exit_losses = [criterion(z, y) for z in exits]
                loss = torch.stack(exit_losses).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total_loss += float(loss.item())

        # -------------------------
        # Validation
        # -------------------------
        model.eval()
        ys = []
        ps = []
        with torch.no_grad():
            for batch in val_loader:
                exits = model.forward_all_exits(**_m_common.batch_inputs(batch))
                # Final exit only for training checkpoint selection.
                logits = exits[-1]
                pred = logits.argmax(dim=1)
                ys.extend(batch["labels"].cpu().numpy())
                ps.extend(pred.cpu().numpy())
        val_metrics = _m_common.metric_dict(ys, ps)
        val_f1 = val_metrics["macro_f1"]
        row = {
            "epoch": ep,
            "train_loss": total_loss / max(len(train_loader), 1),
            "val_final_exit_macro_f1": val_f1,
            "epoch_seconds": time.time() - t0,
        }
        hist.append(row)
        pd.DataFrame(hist).to_csv(history_path, index=False)
        _cfg.append_log(f"CeeBERT epoch {ep:02d} | " f"Train Loss={row['train_loss']:.6f} | " f"Val Macro-F1={val_f1:.6f}")
        if val_f1 > best + 1e-6:
            best = val_f1
            bad = 0
            torch.save(model.state_dict(), save_path)
            _cfg.append_log(f"✓ Saved best CeeBERT checkpoint | " f"Val Macro-F1={best:.6f}")
        else:
            bad += 1
            if bad >= _cfg.EARLY_STOPPING_PATIENCE:
                _cfg.append_log(f"Early stopping at epoch {ep}")
                break
    model.load_state_dict(_cfg.safe_load(save_path))
    return model

@torch.no_grad()
def eval_ceebert(model, loader, threshold, return_predictions=False):
    model.eval()
    ys = []
    ps = []
    probs = []
    depths = []
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=_cfg.DEVICE.type == "cuda"):
            logits, depth = model.forward_early_exit(**_m_common.batch_inputs(batch), threshold=threshold)
        prob = torch.softmax(logits.float(), dim=1)
        pred = prob.argmax(dim=1)
        ys.extend(batch["labels"].cpu().numpy())
        ps.extend(pred.cpu().numpy())
        probs.extend(prob.cpu().numpy())
        depths.append(int(depth))
    out = _m_common.metric_dict(ys, ps)
    # BERT-Mini has L layers.
    # If a sample exits at layer k, approximately k/L
    # of Transformer blocks were executed.
    flops_ratio = float(np.mean(depths) / model.num_layers)
    out.update({
        "active_ratio":
            flops_ratio,
        "attn_active_ratio":
            flops_ratio,
        "ffn_active_ratio":
            flops_ratio,
        "flops_ratio_vs_original_full":
            flops_ratio,
        "flops_reduction_vs_original_full_pct":
            100.0 * (1.0 - flops_ratio),
        "exit_layer_mean":
            float(np.mean(depths)),
        "exit_layer_std":
            float(np.std(depths)),
        "exit_layer_min":
            int(np.min(depths)),
        "exit_layer_max":
            int(np.max(depths)),
    })
    if return_predictions:
        return (out, np.asarray(ys), np.asarray(ps), np.asarray(probs), np.asarray(depths))
    return out

def select_cee_threshold(model, val_loader):
    rows = []
    for threshold in _cfg.CEE_THRESHOLDS:
        metrics = eval_ceebert(model, val_loader, float(threshold))
        # Threshold selection uses validation only.
        score = (metrics["macro_f1"] - _cfg.CEE_COST_WEIGHT * metrics["flops_ratio_vs_original_full"])
        rows.append({
            "threshold":
                float(threshold),
            "val_macro_f1":
                metrics["macro_f1"],
            "val_accuracy":
                metrics["accuracy"],
            "exit_layer_mean":
                metrics["exit_layer_mean"],
            "flops_ratio":
                metrics["flops_ratio_vs_original_full"],
            "flops_reduction_pct":
                metrics["flops_reduction_vs_original_full_pct"],
            "selection_score":
                score,
        })
    table = pd.DataFrame(rows)
    best = (table .sort_values(["selection_score", "val_macro_f1"], ascending=False) .iloc[0])
    _cfg.append_log(
        f"CeeBERT selected threshold="
        f"{best['threshold']:.2f} | "
        f"Val F1={best['val_macro_f1']:.6f} | "
        f"Mean exit={best['exit_layer_mean']:.3f} | "
        f"FLOPs↓={best['flops_reduction_pct']:.2f}%"
    )
    return (float(best["threshold"]), table)
def preflight_ceebert():
    # CeeBERT synthetic test
    _tmp_texts = np.array([
        "The company reported higher profit.",
        "The firm expects lower earnings."
    ])

    _tmp_y = np.array([2, 0])

    _tmp_loader = _m_common.make_original_loader(
        _tmp_texts,
        _tmp_y,
        batch_size=2,
        shuffle=False
    )

    _tmp_batch = next(iter(_tmp_loader))

    _tmp_model = CeeBertMini().to(_cfg.DEVICE)
    _tmp_model.eval()

    with torch.no_grad():
        _tmp_out = _tmp_model.forward_all_exits(
            **_m_common.batch_inputs(_tmp_batch)
        )

    assert len(_tmp_out) == _tmp_model.num_layers

    for z in _tmp_out:
        assert z.shape == (2, _cfg.NUM_CLASSES), tuple(z.shape)

    print(
        "✓ CeeBERT:",
        [tuple(x.shape) for x in _tmp_out]
    )

    del _tmp_model, _tmp_out, _tmp_batch
    _cfg.cleanup_cuda()
