"""Check full value curves on WMT24/25, now development data."""
import numpy as np
import json,os,sys
from pathlib import Path
from rank2.menu import primary,weights,components
from rank2.mt_lock import verify
from rank2.mt_verify import check
from rank2.mt_data import samples,metadata,ROOT,sha,SEL
from rank2.mt_select import adjust
from rank2.mt_eval import utility,rank_matrix
from rank2.mt_inference import Resampling,DRAWS,SEED,average
from rank2.route_inference import wald_lower,bootstrap_upper
from rank2.decision import save

SUM=['History','Pair','Full','Two','Eight','PairOffset','FullOffset','Borda','BordaOffset',
    'Zmean','ZmeanOffset','Rich','NoID','Bonus']
def full_panel(A,B,variant,lock,out,base):
    a,u,w=adjust(A,variant,'select')
    b,r,v=adjust(B,variant,'assess')
    y=b.grade(r)
    assert a.fingerprint()==lock['fingerprint'] and b.fingerprint()==out['fingerprint']
    assert a.systems==b.systems and a.models==b.models and b.unit=='esa'
    choices={k:lock['choices'][k]['choice'] for k in ['Pair','Full','Two','Eight','RRP']}
    s,beta=primary(a.scores,a.grade(u)/100,b.scores,w,choices)
    n,t=y.shape
    s['Hindsight']=y
    s['BestMean']=np.broadcast_to(v@y,y.shape)
    ks=list(range(1,t+1))
    names=list(s)
    Z=np.stack(list(s.values()),axis=2)
    data=[];stats={};shares=[]
    for i in range(0,len(names),4):
        p=weights(Z[:,:,i:i+4],ks)
        item,q,z=components(p,y,v,b.domains)
        data.append(item);shares.append(q)
        for k,x in z.items():stats.setdefault(k,[]).append(x)
    m=np.concatenate(data,axis=1)
    summary={k:np.vstack(x) for k,x in stats.items()}
    share=np.vstack(shares)
    g=summary['grade'];assert m.shape==(n,len(names),t)
    assert np.max(abs(m[:,:,0]-y.mean(1,keepdims=True)))<1.e-9
    assert np.max(abs(summary['signal'][0]))<1.e-9
    raw=[names.index('Raw'+str(i)) for i in range(len(a.models))]
    off=[names.index('Offset'+str(i)) for i in range(len(a.models))]
    assert np.max(abs(m[:,raw].transpose(0,2,1)-utility(b.scores,y)))<1.e-9
    assert np.max(abs(g[raw].max(0)[-1]-out['scores']['FieldOracle']['value']))<1.e-9
    for k in ['Pair','Full','History']:
        assert abs(g[names.index(k),-1]-out['scores']['FixedSystem' if k=='History' else k]['value'])<1.e-9
    rec=dict(n=n,t=t,year=b.year,systems=a.systems,judges=a.models,beta=beta,choices=choices,
        names=names,raw=raw,off=off,stats={k:x.tolist() for k,x in summary.items()},
        raw_share=share[raw].tolist(),offset_share=share[off].tolist())
    inds=[names.index(k) for k in SUM]
    view=base.view(b,v)
    z={}
    for k in [2,4,8,t]:
        sel=inds+raw+off
        d=m[:,sel,k-1]
        z['T' if k==t else str(k)]=view.reduce(d-d[:,:1])
    # Difference between k=2 and k=T at each fixed policy against History.
    z['T-2']=z['T']-z['2']
    return rec,z

def bounds(items):
    mu=[v.value for v in items]
    h=[v.influence for v in items]
    draw=[v.draw-v.value for v in items]
    lo=wald_lower(mu,h)
    hi=bootstrap_upper(mu,draw,gamma=.005)
    pct=np.sort(np.mean([v.draw.min(1) for v in items],axis=0))[int(.05*(len(draw[0])+1))-1]
    return dict(value=float(np.mean([v.min() for v in mu])),lower=float(pct),wald=lo.lower,
        gap=float(lo.gap),upper=hi,wins=sum(int(v.min()>1.e-9) for v in mu))

def reduce_all(items):
    r={}
    for k in items[0]:
        a=[d[k] for d in items]
        u=len(SUM)
        z=average([x[:u] for x in a])
        p={name:z[i].brief() for i,name in enumerate(SUM)}
        neg=[v[u:]*(-1.) for v in a]
        m=[len(v.value)//2 for v in neg]
        fields={key:bounds([v[x:y] for v,(x,y) in zip(neg,selections)]) for key,selections in
            [('overRaw',[(0,j) for j in m]),('overOffset',[(j,2*j) for j in m])]}
        r[k]=dict(n=len(a),vsHistory=p,**fields)
    return r

def main(*variants):
    base=verify();result=check()['analyses']
    m=metadata()
    panels={d.key:d for d in samples('assess',meta=m)}
    rng=Resampling(panels)
    root=Path(os.environ['RANK_PRIVATE'])
    for variant in variants:
        scheme='organizers' if variant=='organizers' else 'main'
        A={d.key:d for d in samples('select',scheme,m)}
        B=panels if scheme=='main' else {d.key:d for d in samples('assess',scheme,m)}
        ids=base['panels'] if variant=='main' else base['variants'][variant]
        r={};sim={}
        for k,v in ids.items():
            if v['unit']!='esa':continue
            r[k],sim[k]=full_panel(A[k],B[k],variant,v,result[variant]['panels'][k],rng)
            print('done',variant,k,r[k]['n'],r[k]['t'],flush=True)
        assert len(r)==(23 if variant in ['main','segment','noblank','nospeech'] else 14)
        out={}
        for year in ('both','wmt24','wmt25','omit_egypt'):
            keys=[k for k in r if (year=='both' or year==r[k]['year'] or (year=='omit_egypt' and 'en-ar_EG' not in k))]
            if keys:out[year]=reduce_all([sim[k] for k in keys])
        save(root/('menu_'+variant+'.json'),dict(job=os.environ['SLURM_JOB_ID'],seed=SEED,draws=DRAWS,lock=sha(SEL),
            variant=variant,panels=r,summary=out,code={k:sha(ROOT/'rank2'/k)
                for k in ['menu.py','menu_dev.py','route.py','mt_inference.py','route_inference.py']}))
        print('PASS',variant,len(r),out['both']['T']['overRaw'])
        del sim
if __name__=='__main__':main(*sys.argv[1:])
