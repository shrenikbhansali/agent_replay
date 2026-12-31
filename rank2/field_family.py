"""All-good quartet distinguished by its own schedule, four shared failures."""
import numpy as np
from itertools import combinations
from rank2.field_search import maps

def search():
    rng=np.random.default_rng(31081)
    L=np.asarray(list(combinations(range(12),4)))
    F,blocks=maps()
    groups=np.array([[0,1,2,3]+[i+4 for i in (0,*t)]+[i+4 for i in range(1,8) if i not in t]
                     for t in combinations(range(1,8),3)])
    layouts=groups[:,F].reshape(-1,12)
    triples=(1<<layouts[:,blocks]).sum(2)
    par=(1<<layouts.reshape(-1,3,4)).sum(2)
    def const(g):
        t=sum(1<<p for p in g)
        h=((par&t)>0).all(1)&((triples&t)!=triples).all(1)
        return int.from_bytes(np.packbits(h,bitorder='little').tobytes(),'little')
    lookup={sum(1<<u for u in g):const(g) for g in L}
    rel=np.array([np.r_[z,sorted(set(range(12))-set(z))] for z in L])
    order=np.argsort(rel,axis=1)
    mask=[[lookup[k] for k in (1<<a[L]).sum(1)] for a in order]
    valid=np.array([[k!=0 for k in row] for row in mask])
    best=1
    def rec(c,avail,pool):
        nonlocal best
        if len(c)>best:
            best=len(c)
            print('found',best,[np.r_[rel[i,layouts[(u&-u).bit_length()-1]],12:16].tolist() for i,u in zip(c,avail)],flush=True)
        if best>=7:return True
        for t in rng.permutation(pool)[:16]:
            new=[u&mask[i][t] for i,u in zip(c,avail)]
            if min(new)==0:continue
            m=(1<<len(layouts))-1
            for i in c:m&=mask[t][i]
            if m and rec(c+[t],new+[m],pool[valid[t,pool]]):return True
        return False
    rec([0],[(1<<len(layouts))-1],np.flatnonzero(valid[0]))
    print('PASS synthetic',best)
if __name__=='__main__':search()
