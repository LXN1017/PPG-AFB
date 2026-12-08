"""Paper architecture. Importing this module does not require clinical records."""
import json
import math
from pathlib import Path
from typing import List
import torch
from torch import nn
from torch.nn import functional as F

cfg = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))

class Burden(nn.Module):
    def __init__(self):
        super().__init__()
        d=cfg['d_model']
        self.states=nn.Embedding(2,d)
        self.missing=nn.Parameter(torch.zeros(d))
        pos=torch.arange(72).float()[:,None]
        freq=torch.exp(torch.arange(0,d,2).float()*(-math.log(10000.)/d))
        pe=torch.zeros(72,d);pe[:,0::2]=torch.sin(pos*freq);pe[:,1::2]=torch.cos(pos*freq)
        self.register_buffer('positions',pe)
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(d,cfg['attention_heads'],cfg['feedforward_dim'],cfg['dropout'],batch_first=True,activation='relu') for _ in range(cfg['encoder_layers'])])
        self.reg=nn.Linear(d,1)
    def forward(self,x,mask):
        e=self.states(x)
        z=mask[:,:,None]*e+(1-mask[:,:,None])*self.missing+self.positions
        for block in self.blocks:z=block(z)
        return self.reg(z[:,-1]).squeeze(-1).sigmoid()

@torch.jit.script
def soft_history(x:torch.Tensor,H:torch.Tensor,bias:torch.Tensor,raw:torch.Tensor,gamma:float):
    weights=F.softplus(raw)
    numerator=torch.zeros_like(H);denominator=torch.zeros_like(H);gap=torch.zeros_like(H)
    ps=torch.jit.annotate(List[torch.Tensor],[])
    for t in range(72):
        history=numerator/denominator.clamp_min(1.e-12)
        if t==0:p=torch.ones_like(H)
        else:p=torch.sigmoid(bias+weights[0]*H/7.+weights[1]*history+weights[2]*gap/72.)
        ps.append(p)
        numerator=gamma*(numerator+p*x[:,t])
        denominator=gamma*(denominator+p)
        gap=1.+(1.-p)*gap
    return torch.stack(ps,dim=1)

class Policy(nn.Module):
    def __init__(self,gamma):
        super().__init__();self.gamma=gamma
        init=cfg['policy_initial_values']
        self.bias=nn.Parameter(torch.tensor(init['bias']))
        vals=torch.tensor([init['w_HATCH'],init['w_history'],init['w_gap']])
        self.raw=nn.Parameter(torch.log(torch.expm1(vals)))
    def forward(self,x,H):return soft_history(x.float(),H,self.bias,self.raw,self.gamma)
    @torch.no_grad()
    def hard(self,x,H):
        weights=F.softplus(self.raw);n=torch.zeros_like(H);den=torch.zeros_like(H);gap=torch.zeros_like(H)
        masks=[];ps=[];hs=[];gs=[]
        for t in range(72):
            history=n/den.clamp_min(1e-12)
            p=torch.ones_like(H) if t==0 else torch.sigmoid(self.bias+weights[0]*H/7+weights[1]*history+weights[2]*gap/72)
            m=(p>=.5).float()
            masks.append(m);ps.append(p);hs.append(history);gs.append(gap)
            observed=torch.where(m.bool(),x[:,t],torch.zeros_like(x[:,t])).float()
            n=self.gamma*(n+observed);den=self.gamma*(den+m)
            gap=1+(1-m)*gap
        return tuple(torch.stack(v,dim=1) for v in [masks,ps,hs,gs])
