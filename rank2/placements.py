"""Find and certify the two best grids with exact or rounded F1."""
import os,json,gzip,itertools
from bisect import bisect_left
from pathlib import Path
from fractions import Fraction as Q
from math import comb
from rank2.ten import (split, initial, gap, cover, nearest, kernel, radius, simple, perturb,
                       read, require, rows, dot)
from rank2.ten_exact import predictor_error
E=Q(1,20000)
STANDARD={
    (32,5):(2,5,10,20,30),
    (32,9):(2,3,5,7,10,16,21,28,32),
    (32,10):(2,3,4,6,9,13,18,24,29,32),
    (64,10):(2,3,5,7,12,19,29,42,54,63),
    (64,11):(2,3,4,7,9,15,22,32,44,56,63),
}

def verify(record,t,m,rounded):
    from rank2.grid_check import volume
    assert (t,m) in STANDARD and record['t']==t and record['m']==m
    assert record['rounded'] is rounded and Q(record['eps'])==E
    values=[];grids=[]
    for grid in record['top']:
        a=tuple(grid['nodes']);grids.append(a)
        assert len(a)==m and a==tuple(sorted(set(a))) and 2<=a[0] and a[-1]<=t
        values.append(max(predictor_error(t,a,E,k,grid['coef'][str(k)])+
            E*rounded*abs(Q(grid['coef'][str(k)].get('1',0))) for k in range(2,t+1)))
        assert values[-1]==Q(grid['radius'])
    assert len(values)==2 and values[0]<=values[1] and grids[0]!=grids[1]
    if not rounded:assert grids[0]==STANDARD[t,m]
    count=0; leaves=0; matched=[];other=Q(1)
    todo=[(initial(t,m),record['tree'])]
    while todo:
        box,rec=todo.pop()
        if len(rec)==4:
            j,v,x,y=rec
            left,right=split(box,j,v)
            todo.extend([(left,x),(right,y)]);continue
        count+=volume(t,list(zip(*box)));leaves+=1
        i,k,B,sign,h=rec
        l,r=gap(t,box,i);assert l<k<r
        base=radius(t,k,kernel(t,nearest(box,i),B,sign)) if B else Q()
        if h is None:
            lo=simple(t,k,E,base)
        elif sum(h[1])==0:
            lo=perturb(t,cover(box),E,h,k,base)
        else:
            # Only exact singleton witnesses use a nonzero first moment.
            den,vs=h
            assert rounded and len(vs)==t and 2*max(map(abs,vs))<=den and not B and box[0]==box[1]
            assert all(E*den*comb(t,s)>=abs(dot(rows(t)[s],vs)) for s in (1,)+box[0])
            lo=radius(t,k,(vs,den))
        if lo<=values[1]:
            assert box[0]==box[1] and box[0] in grids
            assert lo==values[grids.index(box[0])]
            matched.append(box[0])
        else:other=min(other,lo)
    assert sorted(matched)==sorted(grids) and count==comb(t-1,m)
    return dict(t=t,m=m,rounded=rounded,tables=count,leaves=leaves,eps=str(E),nodes=grids,
        radii=list(map(str,values)),pp=[100*float(v) for v in values],
        gap_pp=100*float(values[1]-values[0]),others_lower_pp=100*float(other))

def exact(t,nodes,rounded):
    from rank2.shape import intervals,verify
    p=Q(1,2)
    span={1:(p-rounded*E,p+rounded*E),**{s:(p-E,p+E) for s in nodes}}
    data=intervals(t,span,cap=None)
    bounds=verify(t,span,None,data)
    assert all(lo+hi==1 for lo,hi in bounds.values())
    val,k=max((hi-p,k) for k,(lo,hi) in bounds.items())
    assert k not in nodes and val>E
    proofs=data['proofs']
    den,nums=data['profiles'][proofs[str(k)][1]['profile']]
    h=[2*int(den),[2*int(v)-int(den) for v in reversed(nums)]]
    out=dict(nodes=nodes,radius=str(val),coef={j:b[1]['coef'] for j,b in proofs.items()})
    return val,out,[bisect_left(nodes,k),k,[],0,h]

def generate(t,m,rounded):
    from rank2.ten_search import Search
    # Seed from the first study and its nearest neighbors. This supplies only a pruning threshold.
    nodes=STANDARD[t,m]
    local={nodes}
    for j,x in enumerate(nodes):
        for delta in (-1,1):
            a=nodes[:j]+(x+delta,)+nodes[j+1:]
            if min(a)>=2 and max(a)<=t and tuple(sorted(set(a)))==a:local.add(a)
    candidates={}
    def register(a):
        if a not in candidates:candidates[a]=exact(t,a,rounded)
        return candidates[a]
    def best():
        return sorted(candidates,key=lambda a:(candidates[a][0],a))[:2]
    for a in sorted(local):register(a)
    class Second(Search):
        def prune(self,box):
            if box[0]==box[1]:
                leaf=register(box[0])[2]
                self.target=min(self.target,candidates[best()[1]][0])
                return leaf
            return super().prune(box)
    search=Second(t,m,E,candidates[best()[1]][0],verbose=2000)
    print('seed',t,m,rounded,best(),float(search.target)*100,flush=True)
    tree=search.solve(initial(t,m))
    return dict(t=t,m=m,rounded=rounded,eps=str(E),top=[candidates[a][1] for a in best()],tree=tree)

def one(arg):
    t,m,rounded=arg;root=Path(os.environ['RANK_PRIVATE'])
    z=generate(t,m,rounded)
    path=root/f'two_{t}_{m}_{int(rounded)}.json.gz'
    with gzip.GzipFile(filename=str(path),mode='wb',mtime=0) as writer:
        writer.write(json.dumps(z,separators=(',',':')).encode())
    r=verify(read(path),t,m,rounded)
    print(path.name,r,flush=True);return r

if __name__=='__main__':
    import multiprocessing as mp
    from rank2.acquire import sha
    assert __debug__
    root=Path(os.environ['RANK_PRIVATE'])
    with mp.get_context('spawn').Pool(int(os.environ['SLURM_CPUS_PER_TASK'])) as pool:
        out=pool.map(one,[(t,m,r) for r in (True,False) for t,m in reversed(STANDARD)],chunksize=1)
    (root/'placements.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],
        code=sha(Path(__file__)),reports=out,files={p.name:sha(p) for p in sorted(root.glob('two*.gz'))}),indent=2)+'\n')
