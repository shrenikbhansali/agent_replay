"""Seek strict full-pool ranking certificates after small-budget disclosures."""
from dataclasses import dataclass
from pathlib import Path
import sys, os, time, json
from fractions import Fraction as F
from math import comb
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix,vstack,csr_matrix
from rank2.trajectory import exact
from rank2.verify_prefix import verify
from rank2.panel import load
from rank2.decision import save

@dataclass
class Space:
    n:int
    slots:int
    choices:list
    cost:np.ndarray
    fixed:np.ndarray
    delta:np.ndarray
    matrix:object
    lower:np.ndarray
    upper:np.ndarray

def space(x,a,h,budgets,digits):
    n,t,_=x.s.shape
    s=x.s[:,:,a:a+1]
    profiles,_,_,num,d,w=exact(x.y,s)
    old=[F(int(u),int(v)) for u,v in zip(num[0],d)]
    weights=w[:,[b-1 for b in budgets]+[t-1]]
    choices=[];change=[];cost=[]
    rows=[];cols=[];vals=[]
    strata={}
    for i,(labels,scores,profile) in enumerate(zip(x.y,s[:,:,0],profiles[:,0])):
        p=int(labels.sum())
        if p==0 or p==t:continue
        key=(str(x.strata[i]),p)
        group=strata.setdefault(key,n+len(strata))
        order=np.argsort(-scores,kind='stable')
        y=labels[order];z=scores[order]
        for c in sorted(set(range(1,h+1))|set(range(t-h,t))):
            if z[c-1]==z[c]:continue
            delta=np.roll(profile,-c)-profile
            if not np.any(delta):continue
            shift=p*c-int(y[:c].sum())*t
            j=len(choices)
            choices.append((i,c))
            change.append(delta@weights);cost.append(min(c,t-c))
            rows.append(i);cols.append(j);vals.append(1.)
            if shift:
                rows.append(group);cols.append(j);vals.append(float(shift))
    g=len(strata)
    A=coo_matrix((vals,(rows,cols)),shape=(n+g,len(choices))).tocsr()
    lower=np.zeros(n+g).tolist()
    upper=[1.]*n+[0.]*g
    # Keep solutions safely inside the displayed rounding bin. A neglected
    # boundary can only exclude a feasible witness. All results checked exactly.
    E=np.stack(change).T
    scale=10**(2+digits)
    for k in budgets:
        center=round(old[k-1]*scale)
        offset=float(F(center)-old[k-1]*scale)
        lower.append(offset-.499999);upper.append(offset+.499999)
    A=vstack([A,csr_matrix(E[:-1]*scale/n)],format='csc')
    return Space(n,t,choices,np.array(cost,float),np.array(list(map(float,old))),E[-1],A,np.array(lower),np.array(upper))

def solve(v,target=None,limit=7):
    z=v.fixed[-1]
    if target is None:
        cons=LinearConstraint(v.matrix,v.lower,v.upper)
        ans=[]
        for sign in (1,-1):
            res=milp(sign*v.delta,bounds=Bounds(0,1),constraints=cons,options={'time_limit':limit})
            if res.status!=0:return None
            ans.append(z+sign*res.fun/v.n)
        return ans
    lo,hi=target
    if lo<=z<=hi:return []
    lb,ub=(lo-z)*v.n,(hi-z)*v.n
    A=vstack([v.matrix,csr_matrix(v.delta[None,:])],format='csc')
    cons=LinearConstraint(A,np.r_[v.lower,lb],np.r_[v.upper,ub])
    options={'time_limit':limit,'mip_rel_gap':1.,'node_limit':5000}
    res=milp(v.cost,bounds=Bounds(0,1),constraints=cons,integrality=1,options=options)
    if res.x is None:return None
    idx=np.flatnonzero(res.x>.5)
    assert abs((v.delta[idx]).sum()-(v.delta@res.x))<1e-4
    return [v.choices[i] for i in idx]

def experiment(panel,h,stop,digits,limit):
    x=panel.cached()
    n,t,j=x.s.shape
    budgets=list(range(3,stop+1))
    spaces=[space(x,a,h,budgets,digits) for a in range(j)]
    extrema=[solve(v,None,max(limit,20)) for v in spaces]
    report=dict(h=h,stop=stop,digits=digits,relaxation=extrema,seconds_per_target=limit,attempts=[])
    if any(z is None for z in extrema):return report,None
    mn,mx=max(q[0] for q in extrema),min(q[1] for q in extrema)
    spread=(mx-mn)*n
    print('common width times rows',t,h,stop,digits,spread,flush=True)
    if spread<=0:return report,None
    center=(mn+mx)/2
    for portion,rel in [(.72,.25),(.50,.38),(.32,.44)]:
        half=(mx-mn)*portion/2
        radius=rel*2*half/(j-1)
        if radius*n<.55:
            radius=min(.55/n,.47*2*half/(j-1))
        target=[(c-radius,c+radius) for c in np.linspace(center-half,center+half,j)]
        # Force the first and last bands only on the separating side.
        target[0]=(0.,target[0][1]);target[-1]=(target[-1][0],1.)
        proof=[[None]*j for _ in range(j)]
        rec=dict(portion=portion,radius=radius)
        report['attempts'].append(rec)
        work=sorted(((i,a) for i in range(j) for a in range(j)),key=lambda z:-abs(
            spaces[z[1]].fixed[-1]-(center-half+z[0]*2*half/(j-1))))
        for i,a in work:
            moves=solve(spaces[a],target[i],limit)
            if moves is None:
                rec.update(failed_at=[i,a])
                break
            proof[i][a]=moves
        else:
            try:
                report['verified']=verify(panel,proof,range(1,stop+1),digits,h)
            except ValueError as e:
                rec.update(rejected=str(e))
                print('rejected',e,flush=True);continue
            return report,proof
    return report,None

def main(task,role,configs):
    out=Path(os.environ['RANK_PRIVATE'])
    panel=load(task,role)
    for arg in configs:
        h,stop,digits,limit=map(int,arg.split('-'))
        title=f'{task}_{role}_{arg}'
        tic=time.monotonic()
        print(title,flush=True)
        rep,proof=experiment(panel,h,stop,digits,limit)
        rep.update(task=task,role=role,source=panel.fingerprint(),job=os.environ['SLURM_JOB_ID'])
        if proof is not None:
            save(out/(title+'_proof.json'),proof)
            v=rep['verified']
            print('verified',v['max_cells'],v['min_gap'],flush=True)
        save(out/(title+'_prefix.json'),rep)
        print(title,'time',round(time.monotonic()-tic,3),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2],sys.argv[3:])
