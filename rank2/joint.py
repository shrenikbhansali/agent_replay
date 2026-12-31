"""Can all listed pair orders coexist with incompatible deployment orders?

Development on public PPE tasks. Only compute sufficient witnesses. The scores
attached to an edited slot can move arbitrarily far. They are hypothetical.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from pathlib import Path
import json,os,sys,zipfile
import numpy as np
import crossfit as c,ppe

def read(task):
    ppe.ensure(c.DATA)
    x,meta=ppe.load(c.DATA,task)
    with zipfile.ZipFile(c.DATA/'data.zip') as z:
        def raw(model):
            return json.loads(z.read(f'data/{task}_best_of_k/{model}.json'))
        doc=raw(ppe.FIRST)
        keys=sorted(map(ppe.tag,doc))
        y,b,_,texts,_=ppe.standardize(doc,keys)
        assert np.array_equal(x['y'],y) and np.array_equal(x['original'],b)
        good=np.ones(len(y),dtype=bool)
        for key,v in meta['files'].items():
            if v['errors']:
                good &= ~ppe.standardize(raw(key),keys)[4].any(1)
    def clean(t):return ' '.join(t.split())
    tags=[[(clean(q),clean(b)) for b in bodies] for q,bodies in texts]
    freq=Counter(tag for row in tags for tag in row)
    assert len(tags)==len(y)
    allow=np.array([[freq[tag]==1 for tag in row] for row in tags]) & good[:,None]
    return y,b,x['scores'][:,:,:13],allow

def options(y,b,x,allow):
    o=np.argsort(-x,kind='stable')
    t=len(x)
    f=np.flatnonzero(np.diff(x[o]))+1
    edges=np.r_[0,f,t]
    a=np.r_[0,np.cumsum(y[o],dtype=int)]
    p=int(a[-1])
    m=np.bincount(b.ravel(),minlength=t)
    rel=np.r_[0,np.cumsum((m*(1-2*y.astype(int)))[o])]
    shown=np.r_[0,np.cumsum(m[o])]
    crit=F(int(a[edges[1]]),int(edges[1]))
    opts=[]
    for i,h in zip(edges[1:-1],edges[2:]):
        delta=F(int(a[h]-a[i]),int(h-i))-crit
        if not allow[o[:i]].all() and not allow[o[i:]].all():continue
        if delta.denominator!=1:continue
        # Leading block to bottom or trailing block to top. If either
        # avoids all exposed slots use the cheaper eligible such block.
        choices=[]
        if allow[o[:i]].all():choices.append((int(shown[i]),int(i)))
        if allow[o[i:]].all():choices.append((int(shown[t]-shown[i]),int(i-t)))
        seen,cut=min(choices,key=lambda sc:(bool(sc[0]),abs(sc[1]),sc[1]))
        opts.append((int(delta),int(i*p-t*a[i]),int(rel[i]),int(seen),cut))
    return p,crit,opts

def witness(rows,rule,sign):
    # Unit changes on one row plus optional compensation on another.
    plus=defaultdict(set);zero=defaultdict(set); detail={}
    free=[]
    for r,(p,init,opts) in enumerate(rows):
        for v,grid,rel,seen,cut in opts:
            if v not in (0,sign):continue
            if rule in ('hidden','single','hiddenlocal') and seen:continue
            if rule=='single' and abs(cut)!=1:continue
            if rule=='row' and rel:continue
            if rule in ('local','hiddenlocal') and (rel or grid):continue
            k=(p,grid,rel)
            if not (grid or rel):
                if v:free.append((abs(cut),r,cut))
                continue
            key=(r,k,v)
            if key in detail and abs(detail[key])<=abs(cut):continue
            detail[key]=cut
            if v:plus[k].add(r)
            else:zero[p,-grid,-rel].add(r)
    accepted=[]; used=set()
    for _,r,cut in sorted(free):
        if r not in used:
            accepted.append(((r,cut),));used.add(r)
    pair=[]
    for (p,g,h),I in plus.items():
        for i in I-used:
            for j in zero[p,g,h]-used:
                if i==j:continue
                a=detail[i,(p,g,h),sign];b=detail[j,(p,-g,-h),0]
                pair.append((abs(a)+abs(b),i,a,j,b))
    for _,i,a,j,b in sorted(pair):
        if not used.intersection((i,j)):
            accepted.append(((i,a),(j,b)));used.update((i,j))
    return accepted

def run(task):
    y,b,s,allow=read(task)
    rules=('hiddenlocal','local','single','hidden','row','both')
    stats=defaultdict(list)
    for a in range(13):
        rows=[options(*args) for args in zip(y,b,s[:,:,a],allow)]
        base=sum(q[1] for q in rows)
        for rule in rules:
            lo,hi=(witness(rows,rule,k) for k in [-1,1])
            stats[rule].append([float(base-len(lo)),float(base),float(base+len(hi))])
    print(task,len(y),'base',np.round(np.array(stats['both'])[:,1],2).tolist())
    for rule in rules:
        t=np.array(stats[rule]);left=t[:,0].max();right=t[:,2].min()
        print(task,rule,round(left,3),round(right,3),round(right-left,3),t[:,0].argmax(),t[:,2].argmin())
    return stats

if __name__=='__main__':
    tasks=sys.argv[1:] or c.TASKS
    result={k:run(k) for k in tasks}
    (Path(os.environ['RANK_PRIVATE'])/'screen.json').write_text(json.dumps(result))
    print('PASS joint screen',tasks)
