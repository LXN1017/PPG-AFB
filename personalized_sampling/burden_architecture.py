"""Paper architecture. Importing this module does not require clinical records."""
import json
import math
from pathlib import Path
from typing import List, Optional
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
def sampling_history(x:torch.Tensor, baseline:torch.Tensor, prior:torch.Tensor,
                     weights:torch.Tensor, gamma:float, alpha:float, hard:bool,
                     generator:Optional[torch.Generator]=None):
    history=torch.zeros_like(prior)
    denominator=torch.zeros_like(prior)
    count=torch.zeros_like(prior)
    gap=torch.zeros_like(prior)
    masks=torch.jit.annotate(List[torch.Tensor],[])
    ps=torch.jit.annotate(List[torch.Tensor],[])
    hs=torch.jit.annotate(List[torch.Tensor],[])
    gs=torch.jit.annotate(List[torch.Tensor],[])
    for t in range(72):
        smoothed=(alpha*prior+count*history)/(alpha+count)
        p=torch.ones_like(prior) if t==0 else torch.sigmoid(
            baseline+weights[0]*smoothed+weights[1]*gap/72.)
        r=torch.bernoulli(p,generator=generator) if hard and t>0 else p
        masks.append(r)
        ps.append(p)
        hs.append(smoothed)
        gs.append(gap)
        # The current observation enters the history only after the decision.
        observed=torch.where(r>0,x[:,t],torch.zeros_like(r)) if hard else x[:,t]
        # Update the normalized decayed mean without dividing by a vanishing
        # weight during a gap. The first measurement always has r=1.
        total=denominator+r
        history=history+(r/torch.where(total>0,total,torch.ones_like(total)))*(observed-history)
        denominator=gamma*total
        count=count+r
        gap=1.+(1.-r)*gap
    return (torch.stack(masks,1),torch.stack(ps,1),torch.stack(hs,1),torch.stack(gs,1))


class Policy(nn.Module):
    def __init__(self,gamma,alpha):
        super().__init__()
        self.gamma=float(gamma)
        self.alpha=float(alpha)
        if not 0 < self.gamma < 1:
            raise ValueError("gamma must be between 0 and 1")
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        init=cfg['policy_initial_values']
        self.bias=nn.Parameter(torch.tensor(init['bias']))
        self.w_clinical=nn.Parameter(torch.zeros(len(cfg['clinical_features'])))
        self.w_prior=nn.Parameter(torch.zeros_like(self.w_clinical))
        self.prior_bias=nn.Parameter(torch.zeros(()))
        vals=torch.tensor([init['w_history'],init['w_gap']])
        self.raw=nn.Parameter(torch.log(torch.expm1(vals)))

    def _sample(self,x,clinical,hard,generator=None):
        if clinical.shape != (x.size(0),self.w_clinical.numel()) or not torch.all((clinical==0)|(clinical==1)):
            raise ValueError("Expected five binary clinical features per participant")
        c=clinical.to(dtype=self.w_clinical.dtype)
        baseline=self.bias+c@self.w_clinical
        prior=torch.sigmoid(self.prior_bias+c@self.w_prior)
        return sampling_history(x.float(),baseline,prior,F.softplus(self.raw),
                                self.gamma,self.alpha,hard,generator)

    def forward(self,x,clinical):
        return self._sample(x,clinical,False)[1]

    @torch.no_grad()
    def hard(self,x,clinical,*,generator=None):
        return self._sample(x,clinical,True,generator)
