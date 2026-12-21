"""Preflight on random arrays without consulting the observation or reference files."""
from grade461 import *
from seal461 import rule
import copy
def tests():
    a=layout('O','N')
    codes=sorted({f for rows in a.values() for z in rows.values()for g in z.values()for row in g for f in row})
    i={k:j for j,k in enumerate(codes)}
    n=80; rng=np.random.default_rng(27392)
    for rep in range(4):
        f=rng.integers(-1,4,(len(i),n))
        if rep<3:f.fill(rep-1)
        y=(f==0).astype(int)
        X=dict(fp=f,bag=f,sql=f,empty=f==2,zero=f==3,top_masked=f*0,inp=f+5,out=f+6)
        p={}
        for (k,l),by in a.items():
            if k!=l:continue
            for z in by.values():
                for group in z.values():
                    for r in group:
                        p[' '.join(r)]=[rule([str(x) if x>=0 else None for x in row])for row in f[[i[j]for j in r]].T]
        assert validate(a,i,f,p)==set(p)
        effect,seeds=analyze(a,X,y,i)
        for key in ('I_C','I_S','J_C','J_S'):
            assert bool(np.any(effect[key]))==(rep==3)
        vals=next(iter(p.values()))
        vals[0]=(vals[0]+1)%3
        try:validate(a,i,f,p)
        except AssertionError:pass
        else:raise RuntimeError('broken decision undetected')
    for by in a.values():
        bad=copy.deepcopy(by)
        grp=bad['MM']['shared']
        grp[1]=grp[0]
        try:unit({(0,0):bad})
        except AssertionError:pass
        else:raise RuntimeError('corrupt marginal undetected')
    print('461 fixtures passed')
if __name__=='__main__':tests()
