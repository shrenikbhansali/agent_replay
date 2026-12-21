"""342. Alternative chosen-action scores for the evolving planner."""
import structmodel as sm,structcheck as sc
from routefit import replace
from structmodel import ROOT,sha,read,write
import os,sys,numpy as np,torch
base_loss=sm.loss
base_measure=sc.measure
base=sm.sources
presets=sm.variants
def files():return base()+[ROOT/'src'/f for f in ['structcheck.py','routefit.py','properfit.py']]+[ROOT/'notes'/'342_scores_pre.md']
def settings():
    def choice(k,v=1.):
        return (k,tuple(v*x for x in presets()['full'][1]),0.)
    return dict(brier=choice('square'),brier4=choice('square',4.),brier16=choice('square',16.),hitsoft=choice('hit',.25),
          hitwide=choice('hit',4.),linear=choice('lin'),quadratic=choice('quad'),small=choice('tiny'))
def loss(z,y,k):
    if k=='square':return (z.exp()-y).square().sum()
    if k=='lin':return torch.where(y.bool(),-z,z.exp()).sum()
    if k=='quad':return torch.where(y.bool(),-z,(2.*z).exp()).sum()
    if k=='tiny':return base_loss(z,y,'bit',1.e-8)
    return base_loss(z,y,k)
def measure(z,y,k):
    p=np.exp(z)
    if k=='square':return np.dot(p-y,p-y)
    if k=='lin':return (1.-y)@p-y@z
    if k=='quad':return (1.-y)@(p*p)-y@z
    if k=='tiny':return -(1.-y)@np.log(1.-.99999999*p)-y@z
    return base_measure(z,y,k)
def label(m,a,t):return f'proper342_{m}_{a}_{t}'
def train(m,a,t):
    with replace(sm,sources=files,variants=settings,name=label,loss=loss):
        sm.launch(m,a,t,','.join(settings()))
def check(m,a,t):
    with replace(sc,sources=files,variants=settings,name=label,measure=measure):
        sc.audit(m,a,t)
        d=sc.location(m,a,t)
        write(d/'score_check.json',dict(code=sha(ROOT/'src'/'properfit.py'),verified=sha(d/'verified.json')))
if __name__=='__main__':dict(train=train,check=check)[sys.argv[1]](*sys.argv[2:])
