"""Conditional likelihood of a valid trajectory of independently sampled decisions."""
import torch
def objective(kind,book,z,y):
    lp=z.log_softmax(-1)
    groups=lp[:16].reshape(4,4,3)
    triples=groups[:,1:]
    blank=groups[:,0].gather(1,y[:16:4,None]).sum()
    if len(y)>16:blank=blank+lp[16:].gather(1,y[16:,None]).sum()
    if kind in ('sequence','solo'):
        paths=triples.gather(2,book).sum(1)
        # Each entry has a DIFFERENT output triple, making these events disjoint.
        auxiliary=paths.logsumexp(1).sum()
    elif kind=='marginal':
        allowed=torch.zeros_like(triples,dtype=torch.bool).scatter_(2,book,True)
        auxiliary=triples.masked_fill(~allowed,-torch.inf).logsumexp(-1).sum()
    elif kind=='confidence':
        auxiliary=(triples.exp()*triples).sum()
    else:raise ValueError(kind)
    return -(blank+auxiliary)/len(y)
