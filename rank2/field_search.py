"""Synthetic search for simultaneous sharp examples, independent of any archive."""
from itertools import combinations,permutations
import numpy as np
from rank2 import rounds

def partitions():
    pts=set(range(12))
    for tri in combinations(range(1,12),3):
        L=(0,)+tri;rest=pts-set(L)
        j=min(rest)
        for t in combinations(sorted(rest-{j}),3):
            M=(j,)+t
            yield (L,M,tuple(sorted(rest-set(M))))

def maps():
    # order the three good rows of 4. Deduplicate by transversal incidence.
    u=np.array(list(permutations(range(4))))
    blocks=rounds.rounds(4)[1:,:,:3].reshape(16,3)
    assert blocks.max()<12
    x=np.array([np.r_[a,b+4,c+8] for a in u for b in u for c in u])
    h=(1<<x[:,blocks]).sum(2)
    _,idx=np.unique(np.sort(h,axis=1),axis=0,return_index=True)
    return x[idx],blocks

def search():
    P=np.asarray(list(partitions()),int)
    F,blocks=maps()
    def matches(i,other):
        matrix=(other[:,:,None,:,None]==P[i,None,None,:,None,:]).sum((-1,-2))
        return (matrix>0).all((1,2))
    p=0;q=int(np.flatnonzero(matches(0,P))[0])
    idx=np.flatnonzero(matches(p,P)&matches(q,P))
    P=P[np.r_[p,q,idx]]
    print('space',len(P),len(F),flush=True)
    table=np.zeros((len(P),12),int)
    for i,g in enumerate(P):
        for r,pts in enumerate(g):table[i,pts]=r
    # child_masks[i][j] indexes those orderings in layout i which work
    # for every target row of j. Reuse the 12-name lookup after relabeling.
    relabel=np.argsort(P.reshape(len(P),12),axis=1)
    ids=np.zeros((len(P),len(P)),int)
    feasible=np.zeros_like(ids,dtype=bool)
    for i in range(len(P)):
        feasible[i]=matches(i,P)
        ids[i]=(table[:,P[i].ravel()]*(3**np.arange(12))).sum(1)
    seq=np.unique(ids[feasible])
    print('keys',len(seq),flush=True)
    lookup={}
    for a in range(0,len(seq),48):
        k=seq[a:a+48]
        code=(k[:,None]//3**np.arange(12))%3
        v=code[:,F[:,blocks]]
        m=(~((v[:,:,:,0]==v[:,:,:,1])&(v[:,:,:,1]==v[:,:,:,2]))).all(2)
        lookup.update({x:int.from_bytes(y.tobytes(),'little') for x,y in zip(k,np.packbits(m,axis=1,bitorder='little'))})
    masks=[[lookup.get(z,0) for z in row] for row in ids]
    best=2
    def rec(choices,avail,unseen):
        nonlocal best
        if len(choices)>best:
            best=len(choices)
            print('witness',best,[np.r_[P[i].ravel()[F[(u&-u).bit_length()-1]],12:16].tolist() for i,u in zip(choices,avail)],flush=True)
        if best>=7:return True
        if len(choices)+len(unseen)<=best:return False
        for ii,t in enumerate(unseen):
            new=[u&masks[i][t] for i,u in zip(choices,avail)]
            if min(new)==0:continue
            m=(1<<len(F))-1
            for i in choices:m&=masks[t][i]
            if m and rec(choices+[t],new+[m],[k for k in unseen[ii+1:] if feasible[t,k]]):return True
        return False
    rec([0,1],[masks[0][1],masks[1][0]],list(range(2,len(P))))
    print('PASS search',best)
if __name__=='__main__':search()
