"""Likelihood under set-valued constraints. z is the exact log probability through EOS."""
import torch
def objective(k,z,book,assignment=None):
    if k=='count':
        # factor out the left entries, conditioning over all matched seatings
        return -(z[:,0].sum()+torch.logsumexp(book@(z[:,1]-z[:,0]),0))/8
    if k=='free':return -z.logsumexp(1).mean()
    if k in ('fixed','exchange'):return -z.gather(1,assignment[:,None]).mean()
    raise ValueError(k)
