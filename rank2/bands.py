"""Certificates with a positive utility separation, using independent switches."""
from collections import defaultdict
from pathlib import Path
import hashlib,json,os,sys
import numpy as np
from rank2.sparse import operations,options,verify,weights
from rank2.panel import load
from rank2.decision import K,save

def choose(start,ops,target,above=True):
    """Subset of switches supplying one attainable per-model value on the requested side."""
    sign=1 if above else -1
    if not above:
        z=choose(-start,{-1:ops[1],1:ops[-1]},-target,True)
        return None if z is None else (-z[0],z[1])
    use=[];value=start
    if value>=target:
        for g,edits in ops[-1]:
            if value-g>=target:
                value-=g;use.extend(edits)
    else:
        value+=sum(g for g,_ in ops[1])
        if value<target:return None
        for g,edits in ops[1]:
            if value-g>=target:value-=g
            else:use.extend(edits)
    assert value>=target
    return value,use

def design(initial,ops,gap,lead=None):
    lo=[v-sum(g for g,_ in op[-1]) for v,op in zip(initial,ops)]
    hi=[v+sum(g for g,_ in op[1]) for v,op in zip(initial,ops)]
    # Use the smallest available high as a cap for the top band.
    if max(lo)>=min(hi):return None
    bands=[[choose(v,op,max(lo),False) for v,op in zip(initial,ops)]]
    for level in range(1,len(initial)-1):
        target=max(z[0] for z in bands[-1])+gap
        add=[choose(v,o,target) for v,o in zip(initial,ops)]
        if any(z is None for z in add):return None
        bands.append(add)
    top=[choose(v,o,min(hi)) for v,o in zip(initial,ops)]
    if min(z[0] for z in top)-max(z[0] for z in bands[-1])<(gap if lead is None else lead):return None
    bands.append(top)
    return bands

def construct(panel,k,h):
    x=panel.cached()
    n,t,j=x.s.shape
    strata=[(str(x.strata[i]),int(x.y[i].sum())) for i in range(n)]
    groups=defaultdict(list)
    for i,v in enumerate(strata):groups[v].append(i)
    d=weights(t,k)[0]*n
    init=[];plans=[]
    for a in range(j):
        opts=[options(y,s,k) for y,s in zip(x.y,x.s[:,:,a])]
        init.append(sum(row[0][2] for row in opts))
        plans.append({sg:operations(opts,list(groups.values()),h,sg) for sg in (-1,1)})
    def certify(bands):
        summary=[]; proof=[]
        for band in bands:
            levels=[];slots=[];rows=[];cuts=[]
            for a,(value,changes) in enumerate(band):
                cur=init[a];shifts=defaultdict(int);count=0
                assert len(set(i for i,_ in changes))==len(changes)
                entry=[]
                for r,op in changes:
                    verify(x.y[r],x.s[r,:,a],k,op)
                    z=options(x.y[r],x.s[r,:,a],k)
                    assert op in z and op[1]<=h
                    cur+=op[2]-z[0][2];shifts[strata[r]]+=op[0];count+=op[1]
                    entry.append([int(r),int(op[3])])
                assert cur==value and all(u==0 for u in shifts.values())
                slots.append(count);rows.append(len(changes));levels.append(cur)
                cuts.append(sorted(entry))
            proof.append(cuts)
            summary.append([min(levels),max(levels),max(slots),max(rows)])
        gaps=[b[0]-a[1] for a,b in zip(summary,summary[1:])]
        assert len(bands)==j and min(gaps)>0
        data=dict(min_gap=min(gaps)/d,lead=gaps[-1]/d,max_cells=max(v[2] for v in summary),
            max_rows=max(v[3] for v in summary),d=str(d),bands=[[str(l),str(u),a,b] for l,u,a,b in summary],
            sha256=hashlib.sha256(json.dumps(proof,separators=(',',':')).encode()).hexdigest())
        return data,proof
    out={};priv={}
    first=design(init,plans,1)
    if first is not None:
        left=1;right=d//(j-1)+1
        while right-left>max(1,d//10**9):
            mid=(left+right)//2
            if design(init,plans,mid):left=mid
            else:right=mid
        out['order'],priv['order']=certify(design(init,plans,left))
        # For the lead comparison keep all remaining adjacent gaps at least
        # 0.01 percentage points whenever supported.
        b=design(init,plans,min(left,(d+9999)//10000))
        out['leader'],priv['leader']=certify(b)
    return out,priv

def run(task,role):
    p=load(task,role)
    t=p.y.shape[1]
    out=Path(os.environ['RANK_PRIVATE'])
    info={};proof={}
    for k in sorted({K[task],t}):
        # Rebuild both largest score shift sets and more constrained variants.
        for h in sorted({min(t//2,h) for h in (1,2,4,8,16,32)}):
            public,cuts=construct(p,k,h)
            info[f'{k}_{h}']=public
            proof[f'{k}_{h}']=cuts
            if public:
                print(task,role,k,h,*(round(public[m][x]*100,4) for m,x in [('order','min_gap'),('leader','lead')]),
                      'slots',public['order']['max_cells'],flush=True)
    save(out/f'{task}_{role}_bands.json',dict(config=info,source=p.fingerprint()))
    (out/f'{task}_{role}_cuts.json').write_text(json.dumps(proof,separators=(',',':')))
if __name__=='__main__':
    for task in sys.argv[1:]:
        for role in ('deployment','selection'):run(task,role)
