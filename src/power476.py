"""Conditional planning numbers for separate populations. No labels beyond graded pilot outputs."""
from grade466 import ROOT,read,write,sha,REF,layout,analyze,detail,mean,diff,np,csvfile,sys,os,Path
from chance467 import loadstage
from grade469 import describe
from statistics import NormalDist
import csv,math
BASE=ROOT/'results/program'
D=BASE/'476'
N=NormalDist()
def val(p):
    z=read(p/'graded.json')
    assert all(sha(p/k)==t for k,t in z['files'].items())
    return dict(np.load(p/'cases.npz',allow_pickle=False))
def outcome():
    p=BASE/'461/independent'
    x=loadstage('independent')
    arms=layout('C','N')
    a,_=analyze(arms,x,x['Y'],{k:i for i,k in enumerate(x['keys'])})
    for k,e in [('I_C',.02),('I_S',.015),('J_C',.01)]:
        yield '461',p/'CN.csv',k,a[k],x['db'],e
    p=BASE/'466/olmo7';z=val(p);arms=layout('O','N')
    ok=(z['pass_count']==32).astype(np.int8)
    ref=read(REF)['answers']
    ix={k:i for i,k in enumerate(z['keys'])}
    op=np.array([ref[u]['op']for u in z['ids']])
    ids={(ref[u]['family'],ref[u]['pos']):i for i,u in enumerate(z['ids'])}
    examples=np.array([[ids[f,t]for f in sorted({f for f,t in ids})]for t in range(3)])
    a,_=analyze(arms,z,ok,ix)
    for k,e in [('I_C',.02),('I_S',.015),('J_C',.01)]:yield '466',p/'multi.csv',k,a[k],op,e
    a=detail(arms,ix,z,ok,z,examples)
    for k,e in [('I_repeat_wrong',.02),('I_repeat_foil',.005)]:yield '466',p/'interpretation.csv',k,a[k],op,e
    p=BASE/'469/7';z=val(p)
    b={k:mean([describe(z['out'][i],z['fp'][i],z['weak'][i])for i,u in enumerate(z['arms'])if u.startswith(k)])for k in 'DM'}
    a=diff(b['M'],b['D'])
    for k,e in [('U_accuracy',.10),('U_both',.10),('conflict_accuracy',.05),('harm_accuracy',.025)]:
        yield '469',p/'all.csv','M-D_'+k,a[k],z['op'],e
def analyze_power(t,p,k,x,g,e):
    z={r['contrast']:r for r in csv.DictReader(p.open())}
    assert abs(x.mean()-float(z[k]['mean']))<1e-10
    # Linearization of the cluster ratio estimator. For equal cluster sizes this is just the cluster SD.
    names,ix=np.unique(g,return_inverse=True)
    m=len(names);n=len(g)
    dist=np.bincount(ix,weights=x-x.mean())*(m/n)
    sd=dist.std(ddof=1)
    # Pilot variance is noisy. Store the upper quantile from bootstrapping centered, scaled cluster contributions.
    rng=np.random.default_rng(476)
    sd90=np.quantile(np.std(rng.choice(dist,(10000,m),replace=True),axis=1,ddof=1),.90)
    z80=N.inv_cdf(.975)+N.inv_cdf(.80);z90=N.inv_cdf(.975)+N.inv_cdf(.90)
    z2=N.inv_cdf(.9875)+N.inv_cdf(.90)
    counts=np.bincount(ix)
    left=x.mean()-np.bincount(ix,weights=x-x.mean())/(n-counts)
    return dict(study=t,contrast=k,n=n,clusters=m,effect=x.mean(),smallest_left=left.min(),largest_left=left.max(),
        sd=sd,sd90=sd90,target=e,power80=math.ceil((z80*sd/e)**2),power90=math.ceil((z90*sd/e)**2),
        guard90=math.ceil((z2*max(sd,sd90)/e)**2),mde90_100=z90*sd/10,mde90_300=z90*sd/math.sqrt(300))
def run():
    os.umask(0o077);D.mkdir(exist_ok=True,parents=True)
    rows=[];pinned={}
    for t,p,k,x,g,e in outcome():
        rows.append(analyze_power(t,p,k,x,g,e));pinned[str(p.relative_to(ROOT))]=sha(p)
    csvfile(D/'planning.csv',rows)
    print('done',write(D/'audit.json',dict(sha=sha(Path(__file__)),tables=pinned,output=sha(D/'planning.csv'))))
if __name__=='__main__':run()
