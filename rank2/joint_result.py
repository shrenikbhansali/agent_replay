"""Check GPQA swap bounds and measure generality on the other four PPE tasks.

Every swap touches two eligible hidden slots in disjoint rows of matching
composition and with the same grade. Admitted swaps preserve all tie blocks.
The sharpness argument is restricted to integer changes in expected total grade.
"""
from collections import Counter
from fractions import Fraction as F
from math import ceil,floor
import json,os,zipfile
from pathlib import Path
import numpy as np
from rank2.joint_swap import read,c,ppe,edges_for,choose

def unit(y,x):
    m=x==x.max()
    return F(int(np.sum(m&y)),int(m.sum()))

def check(y,b,x,allow,groups,within,edges,sign):
    used=set()
    for i,j,r,s in edges:
        assert i not in used and r not in used and i!=r
        used.update((i,r))
        assert not within or groups[i]==groups[r]
        assert allow[i,j] and allow[r,s] and j not in b[i] and s not in b[r]
        assert y[i].sum()==y[r].sum() and y[i,j]==y[r,s]
        delta=0
        for a,h,w,up in ((i,j,x[r,s],False),(r,s,x[i,j],True)):
            v=x[a].copy()
            v[h]=w
            old=x[a,:,None]-x[a,None,:]
            new=v[:,None]-v[None,:]
            assert np.array_equal(new==0,old==0)
            allslot=(np.sign(new)-np.sign(old)).astype(int)
            exp=np.zeros_like(allslot)
            exp[h,:]=2 if up else -2
            exp[:,h]=-exp[h,:]
            exp[h,h]=0
            assert np.array_equal(allslot,exp)
            assert np.array_equal(x[a,b[a]],v[b[a]])
            hit=unit(y[a],v)-unit(y[a],x[a])
            assert hit in (0,sign)
            delta+=hit
        assert delta==sign

def required(base,last_to_first,lead):
    """Integer change in final count with bottom fixed, others minimal."""
    z=base[last_to_first[0]]
    vals=[z]
    for j in last_to_first[1:]:
        d=z-base[j]
        gap=lead if j==last_to_first[-1] else F(0)
        z=base[j]+max(floor(d)+1,ceil(d+gap))
        vals.append(z)
    return vals

def audit(task):
    y,b,X,allow=read(task)
    with zipfile.ZipFile(c.DATA/'data.zip') as z:
        raw=json.loads(z.read(f'data/{task}_best_of_k/{ppe.FIRST}.json'))
        groups=[q[1] for q in sorted(map(ppe.tag,raw))]
    bases=[]
    caps=[[],[]]
    for j in range(13):
        x=X[:,:,j]
        v,es=edges_for(y,b,x,allow,groups)
        assert sum(unit(a,w) for a,w in zip(y,x))==v
        bases.append(v)
        for mode in (0,1):
            capacity=[]
            for sign,raw in zip((-1,1),es):
                accepted=choose(raw,mode)
                check(y,b,x,allow,groups,mode,accepted,sign)
                capacity.append(len(accepted))
            caps[mode].append(capacity)
    rows=len(y)
    notes={}
    for mode in (0,1):
        cap=caps[mode]
        lo=max(floor(v)-a for v,(a,h) in zip(bases,cap))
        hi=min(floor(v)+h for v,(a,h) in zip(bases,cap))
        res=dict(common_floor=[lo,hi],strict_floor_ladder=bool(hi-lo>=12),checked_swaps=sum(map(sum,cap)))
        if hi-lo>=12:
            res['sufficient_lead_pp']=100*(hi-lo-12)/rows
        if task=='gpqa':
            a,w=((210,231) if mode else (203,241))
            assert a>=lo and w<=hi
            bound=max(max(abs(floor(v)-t) for t in (a,w)) for v in bases)
            gap=min(w+vi%1-(a+11+vj%1) for i,vi in enumerate(bases)
                    for j,vj in enumerate(bases) if i!=j)
            res.update(ladder=[a,a+11,w],max_swaps=bound,min_lead_pp=float(100*gap/rows))
            if mode==0:
                assert bound==43 and gap>=F(rows,20)
                order=[1,9,3,2,12,11,10,6,5,4,7,0,8]
                assert sorted(order)==list(range(13))
                vals=required(bases,order,F(rows,20))
                diff=vals[-1]-bases[order[-1]]
                # With at most d swaps per column, bottom may decrease by
                # at most d. Minimal subsequent values also shift by -d.
                # Top may increase by at most d. Hence diff <= 2d.
                assert diff==85 and ceil(diff/2)==bound
                res.update(necessary_if_integer=ceil(diff/2),last_to_first=order,
                           top_increment_at_fixed_bottom=int(diff))
        notes['within' if mode else 'pooled']=res
    print(task,notes)
    return dict(rows=rows,models=13,slots=32,**notes)

if __name__=='__main__':
    res={task:audit(task) for task in c.TASKS}
    save=dict(job=os.environ['SLURM_JOB_ID'],tasks=res)
    (Path(os.environ['RANK_PRIVATE'])/'joint_result.json').write_text(json.dumps(save,indent=2)+'\n')
    print('PASS joint_result')
