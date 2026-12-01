"""Pi Light: model. Refactored from the supplied notebooks."""

from .config import BertConfig, BertModel, nn, torch
from . import config as _cfg
from . import features as _m_features

# Mục 7 – PI-guided adaptive routing
# Router architecture giữ nguyên; adaptive budget được áp dụng trong training loss.

class AdaptivePruningBERT(nn.Module):
    def __init__(self, backbone=None):
        super().__init__()

        if backbone is None:
            backbone_config=BertConfig.from_pretrained(_cfg.MODEL_NAME)
            backbone=BertModel.from_pretrained(_cfg.MODEL_NAME,config=backbone_config)
        self.backbone=backbone
        self.layers=self.backbone.encoder.layer
        self.num_layers=len(self.layers)

        h=int(self.backbone.config.hidden_size)
        self.hidden_size=h
        self.intermediate_size=int(self.backbone.config.intermediate_size)

        self.pi_encoder=nn.Sequential(
            nn.Linear(_m_features.PI_DIM,_cfg.PI_LATENT),
            nn.GELU(),
            nn.LayerNorm(_cfg.PI_LATENT)
        )

        router_in=h+_cfg.PI_LATENT
        self.routers=nn.ModuleList([
            nn.Sequential(
                nn.Linear(router_in,_cfg.ROUTER_HIDDEN),
                nn.GELU(),
                nn.Linear(_cfg.ROUTER_HIDDEN,2)
            )
            for _ in range(self.num_layers)
        ])

        for router in self.routers:
            nn.init.normal_(router[-1].weight,mean=0.0,std=0.02)
            nn.init.zeros_(router[-1].bias)

        self.classifier=nn.Sequential(
            nn.Dropout(.2),
            nn.Linear(h,256),
            nn.GELU(),
            nn.Dropout(.2),
            nn.Linear(256,_cfg.NUM_CLASSES)
        )

    def _extended_mask(self,attention_mask,dtype):
        ext=attention_mask[:,None,None,:].to(dtype=dtype)
        return (1.0-ext)*torch.finfo(dtype).min

    @staticmethod
    def _ste_gate(prob,threshold=.5):
        hard=(prob>=threshold).to(prob.dtype)
        return hard.detach()-prob.detach()+prob

    def forward(
        self,input_ids,attention_mask,token_type_ids=None,pi_features=None,
        temperature=1.0,threshold=_cfg.HARD_THRESHOLD,hard_skip=False,return_route=False
    ):
        if hard_skip and input_ids.size(0)!=1:
            raise ValueError("hard_skip=True requires batch_size=1")

        h=self.backbone.embeddings(input_ids=input_ids,token_type_ids=token_type_ids)
        ext_mask=self._extended_mask(attention_mask,h.dtype)
        pi_z=self.pi_encoder(pi_features.float())

        all_probs=[]
        all_hard=[]

        for layer_idx,layer in enumerate(self.layers):
            route_in=torch.cat([h[:,0],pi_z],dim=1)
            logits=self.routers[layer_idx](route_in)
            probs=torch.sigmoid(logits/max(float(temperature),1e-4))
            hard=(probs>=threshold).to(probs.dtype)
            gates=self._ste_gate(probs,threshold) if self.training and not hard_skip else hard

            if hard_skip:
                if bool(hard[0,0].item()):
                    h=attention_output(layer, h, ext_mask)
                if bool(hard[0,1].item()):
                    h=layer.output(layer.intermediate(h),h)
            else:
                attn_out=attention_output(layer, h, ext_mask)
                h=h+gates[:,0:1].unsqueeze(-1)*(attn_out-h)

                ffn_out=layer.output(layer.intermediate(h),h)
                h=h+gates[:,1:2].unsqueeze(-1)*(ffn_out-h)

            all_probs.append(probs)
            all_hard.append(hard)

        logits=self.classifier(h[:,0])

        if return_route:
            return logits,torch.stack(all_probs,dim=1),torch.stack(all_hard,dim=1)
        return logits

def attention_output(layer, hidden, mask):
    result = layer.attention(hidden, attention_mask=mask, output_attentions=False)
    return result if isinstance(result, torch.Tensor) else result[0]
