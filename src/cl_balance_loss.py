"""One constrained log-likelihood or cross-entropy with bias-corrected soft targets."""
import torch
import torch.nn.functional as F
def objective(k,book,z,y):
    single=F.cross_entropy(z,y,reduction='sum',ignore_index=-1)
    lp=z[:18].reshape(2,9,3)[:,:6].log_softmax(-1)
    if k=='marginal':
        allow=torch.zeros_like(lp,dtype=torch.bool).scatter_(2,book,True)
        return (single-lp.masked_fill(~allow,-torch.inf).logsumexp(-1).sum())/len(z)
    if k in ('crossed','centered'):
        pos=[0,1,5,3,4,2]
        book=book[:,pos];lp=lp[:,pos]
    else:assert k=='balanced'
    path=lp.gather(-1,book).reshape(2,2,3,4).sum(2)
    if k=='centered':
        centered=lp.detach()-lp.detach().mean(1,keepdim=True)
        q=centered.gather(-1,book).reshape(2,2,3,4).sum(2).softmax(-1)
        return (single-(path*q).sum())/len(z)
    return (single-path.logsumexp(-1).sum())/len(z)
