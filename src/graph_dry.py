"""No GPU scoring or labels. Check matching training inputs, losses and cancellation before an expensive run."""
from graph_train import grouped,scheduled,encode_batch,METHODS
from graph_public import AREACODES,load
from types import SimpleNamespace
from collections import Counter
import torch,numpy as np,sys
def dry(m,a):
    area=AREACODES[a]
    data=load(area)
    ledger={}
    for p in METHODS:
        code,info,bank,profile,record=scheduled(SimpleNamespace(area=a,model=m,method=p,version='t',seed=279,collector='both'))
        ledger[p]=info['batches']
        torch.manual_seed(279)
        chars=0
        for b in info['batches']:
            strings=encode_batch(area,data,b)
            chars+=sum(map(len,strings))
            assert len(strings)==32 and sum(n for n,v in b['groups'])==16
            z=torch.randn(32,2,dtype=torch.double,requires_grad=True)
            y=torch.tensor([1,0]*16)
            loss=grouped(z,y,b['groups'],p)
            assert torch.isfinite(loss)
            loss.backward()
            assert torch.isfinite(z.grad).all() and z.grad.abs().sum()>0
            if p in ('joint','cycle'):
                shifts=Counter()
                for i,(u,k,w)in enumerate(b['pairs']):
                    menu=data[('stream',u)]['menu']
                    for j,v in enumerate((k,w)):
                        shifts[menu[v[0]],menu[v[1]]]+=float(z.grad[2*i+j,1])
                assert max(map(abs,shifts.values()))<1e-8
        print('checked',code,chars,flush=True)
    for x,y in [('uniform','ce'),('marginal','cycle'),('local','joint')]:assert ledger[x]==ledger[y]
if __name__=='__main__':
    for a in sys.argv[2:]:dry(sys.argv[1],a)
