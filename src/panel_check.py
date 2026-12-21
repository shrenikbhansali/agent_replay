"""Independent, literal random permutations and joint moments of two audits."""
import sys,math
import numpy as np
import stats_io as io
import reserve
import cohort
import migration as mig
import panel_risk as risk
from panel_report import verified


def grades(name,t):
    if name=='migration':
        info=io.load(mig.BASE/'valid.json')
        file=mig.folder(t)/'full.npz'
        assert io.digest(file)==info['files'][str(t)]
        with np.load(file) as z:return z['err']
    size=int(name)
    info=io.load(cohort.path(size)/'valid.json')
    file=cohort.path(size)/'all.npz'
    assert io.digest(file)==info['file']
    with np.load(file) as z:return z['bits'][:,cohort.base(t)]


def moments(r,a,truth,metric,method,identity):
    err=a-truth
    out=[]
    for i,j in [(0,0),(0,1),(1,1)]:
        Z=err[:,i]*err[:,j]
        mu=float(Z.mean())
        exact=float(metric[i,j])
        v=Z.std(ddof=1)/math.sqrt(len(Z))
        if not v:assert abs(mu-exact)<=1.e-14
        delta=(mu-exact)/v if v else 0.
        out.append(dict(**identity,method=method,i=i+1,j=j+1,samples=len(Z),mse=mu,expected=exact,
                se=v,standardized=delta,bias=err[:,i].mean(),bias_se=err[:,i].std(ddof=1)/math.sqrt(len(Z))))
    return out


def simulate(name,i,row,reps,W):
    seed=[75187,int(name) if name!='migration' else 0,i,W]
    rng=np.random.default_rng(seed)
    n,m,_,t,_,gram=risk.from_record(row)
    y,x1,x2=grades(name,i)
    assert n==len(y) and m==y.sum()
    reg=(1-np.stack([x1,x2]).T)*y[:,None]
    assert np.array_equal(reg.astype(int).T@reg.astype(int),gram)
    truth=np.array(t)/n
    j=reserve.table(n,W)
    # Use full literal orders and compute affordability from their cumulative
    # costs, independent of the GPU controller or terminal probabilities.
    quota=np.zeros((reps,2));curve=np.zeros_like(quota);pair=np.zeros_like(quota)
    index=np.arange(1,n+1)
    for q in range(reps):
        order=rng.permutation(n)
        hits=np.flatnonzero(y[order])
        pos=np.cumsum(y[order])
        s=int(np.searchsorted(index+W*pos,n,side='right'))
        c=int(pos[s-1])
        quota[q]=reg[order[hits[:c]]].sum(axis=0)/s
        s=int(np.searchsorted(index+W*j[pos],n,side='right'))
        c=int(pos[s-1])
        if c:
            verify=order[rng.choice(hits[:c],size=int(j[c]),replace=False)]
            curve[q]=c/s*reg[verify].mean(axis=0)
        pair[q]=reg[order[:n//(W+1)]].mean(axis=0)
    key=dict(panel=i,charge=W,n=n,seed=seed)
    nc=n//(W+1)
    v=(gram/n-np.outer(truth,truth))*(n-nc)/((n-1)*nc)
    out=moments(row,pair,truth,v,'uniform',key)
    out+=moments(row,curve,truth,risk.reserve_risk(n,m,gram,W)['mse'],'reserve',key)
    out+=moments(row,quota,truth,risk.quotas(n,m,gram,W)['mse'],'quota',key)
    print(key,'max standardized',max(abs(z['standardized']) for z in out))
    return out


def main(name):
    f,s,cases=verified(name)
    out=[]
    for i,row in enumerate(cases):
        for W in ([2,20] if name=='migration' else [2]):
            out+=simulate(name,i,row,4096 if name!='migration' else 8192,W)
    io.write(f'{f}/literal_{s}.csv',out)


if __name__=='__main__':main(sys.argv[1])
