"""Unit test of the exact argument ordering and the majorizer gradient, distinct from the SciPy check."""
import torch
from types import SimpleNamespace
from graph_train import encode_batch
from profile_run import criterion,ingredients,AREACODES,load,LOSSES
def run(m,a):
    area=AREACODES[a]
    data=load(area);y=torch.tensor([1,0]*16)
    for config in ['none','shared','memory','both','wide']:
        log,bank=ingredients(SimpleNamespace(model='olmo'+str(m),area=a,seed=279,config=config))
        n=0
        for row in log['batches']:
            prompts=encode_batch(area,data,row);assert len(prompts)==32
            for u,good,bad in row['pairs']:
                key='nodes'if row['mode']=='node'else'links'
                assert good in bank[u][key]and bad not in bank[u][key]
            par=torch.tensor(row['params'],dtype=torch.double)
            for method in LOSSES:
                z=torch.zeros(32,2,dtype=torch.double)
                z[1::2,1]=par[:,0]
                z.requires_grad_()
                v=criterion(method,z,y,par,row['tau'])
                v.backward()
                assert torch.isfinite(v)and torch.isfinite(z.grad).all()
                if method=='step':
                    assert abs(v)<1e-8
                    assert torch.allclose(z.grad[1::2,1],par[:,1].exp()*par[:,3]/16,atol=1e-8)
                    assert torch.allclose(z.grad[::2,1],-z.grad[1::2,1])
                n+=1
        print('verified',m,a,config,n,flush=True)
if __name__=='__main__':
    torch.manual_seed(283)
    for m in (1,7):
        for a in ('m','h'):run(m,a)

