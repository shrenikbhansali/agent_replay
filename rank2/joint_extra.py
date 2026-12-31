"""How much room do extra small budgets leave under score swaps? Development LP."""
from fractions import Fraction as Q
import json,os
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from rank2.joint_swap import read,edges_for
from rank2.trajectory import exact

def setup(y,b,allow,x):
    total,packs=edges_for(y,b,x,allow,np.zeros(len(y)))
    edges=sorted({(i,r) for pack in packs for _,_,i,j,r,s in pack})
    n=len(y)
    prof,p,den,num,d,w=exact(y,x[:,:,None])
    orig=[Q(v,div) for v,div in zip(num[0],d)]
    assert Q(total,n)==orig[-1]
    gg=prof[:,0]
    drop=np.roll(gg,-1,axis=1)-gg
    gain=np.roll(gg,1,axis=1)-gg
    i,r=np.array(edges).T
    values=(drop[i]+gain[r])@w
    assert np.max(abs(values[:,:2]))<1e-13 and set(values[:,-1])=={-1,1}
    m=len(edges)
    eq=sparse.csc_matrix((np.ones(2*m),(np.r_[i,r],np.tile(np.arange(m),2))),shape=(n,m))
    return edges,eq,values,orig

def solve(data,ks,cap,sign):
    edges,eq,values,orig=data
    n,m=eq.shape
    # Hold the disclosed means fixed to two decimals in percent.
    lower=[];upper=[];a=[]
    for k in ks:
        z=orig[k-1];value=round(z*10000)
        # Include both endpoints for a numerical screen.
        lower.append(float((Q(2*value-1,20000)-z)*n))
        upper.append(float((Q(2*value+1,20000)-z)*n))
        a.append(values[:,k-1])
    A=sparse.vstack([eq,np.array(a),-np.array(a),np.ones((1,m))],format='csc')
    rhs=np.r_[np.ones(n),upper,-np.array(lower),cap]
    t=linprog(-values[:,-1]*sign,A_ub=A,b_ub=rhs,method='highs-ds')
    assert t.success,t.message
    return -t.fun

def run():
    y,b,X,allow=read('gpqa')
    out={}
    for j in (1,8,12,3,0,2,4,5,6,7,9,10,11):
        data=setup(y,b,allow,X[:,:,j])
        x=float(512*data[-1][-1])
        records={}
        for cap in (43,80,256):
            for ks in [(4,),(4,8),(4,8,16),(3,4,5),(8,),(16,)]:
                a,beta=(solve(data,ks,cap,k) for k in (-1,1))
                records[str((cap,ks))]=[x-a,x+beta]
        out[j]=records
        print('model',j,'edges',len(data[0]),'at 80',[[round(z,1) for z in v] for k,v in records.items() if k.startswith('(80,')])
    for key in records:
        lo=max(v[key][0] for v in out.values());hi=min(v[key][1] for v in out.values())
        print('width',key,round(lo,2),round(hi,2),round(hi-lo,2))
    (Path(os.environ['RANK_PRIVATE'])/'screen.json').write_text(json.dumps(out))
    print('PASS joint_extra')
if __name__=='__main__':run()
