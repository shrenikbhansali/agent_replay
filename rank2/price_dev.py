"""Cross-check three independent formulations and characterize past QE deployments."""
import json,os,time,sys
from pathlib import Path
import numpy as np
from rank2.menu import weights,components
from rank2.flow_price import solve
from rank2.flow import direct,MenuFlow
from rank2.mt_data import ROOT,sha,samples,metadata
from rank2.mt_eval import group_weights
from rank2.decision import save

def compare(seed=73915):
    rng=np.random.default_rng(seed)
    dif=[];steps=[];err=[]
    for t in (2,3,5,7):
        for rep in range(4):
            n=4;w=rng.exponential(size=n);w/=w.sum()
            y=rng.integers(0,rep*20+2,(n,t)).astype(float)
            s=rng.integers(0,3,(n,t,1))
            p=weights(s,list(range(1,t+1)))[:,:,0]
            for k in range(1,t+1):
                v=p[:,:,k-1]
                z=solve(y,w,k,v);q=w@v
                a=MenuFlow(y,w,k).solve(q)
                d=direct(y,w,q,k)
                dif.append(float(np.ptp([a['flow'],d,z['upper'],z['flow']])))
                steps.append(z['iterations']);err.append(z['residual'])
    assert max(dif)<1.e-6 and len(dif)==68
    return dict(seed=seed,n=len(dif),max_gap=max(dif),iterations=max(steps),error=max(err))

def panel(d,rec,rules):
    w=group_weights(d.groups);y=d.grade();t=len(d.systems)
    assert rec['t']==t and rec['systems']==d.systems and rec['judges']==d.models
    ks=[2,4,8,t]
    out={};seen={}
    for name in rules:
        j=rec['choices'][name]
        if j not in seen:
            seen[j]={}
            pr=weights(d.scores[:,:,[j]],ks)
            for col,k in enumerate(ks):
                p=pr[:,:,0,col]
                assert abs(w@p-np.array(rec['raw_share'][j][k-1])).max()<1.e-10
                try:a=solve(y,w,k,p)
                except Exception as exc:raise RuntimeError((d.key,k,name)) from exc
                F=lambda z:rec['stats']['grade'][rec['names'].index(z)][k-1]
                assert abs(a['grade']-F(name))<1.e-9 and abs(a['oracle']-F('Hindsight'))<1.e-9
                a.update(history=F('History'),bestmean=F('BestMean'),share_loss=a['oracle']-a['upper'],
                         target_loss=a['upper']-a['grade'],needed=F('History')-a['upper'])
                assert abs(a['target_loss']+a['share_loss']-F('Hindsight')+F(name))<1.e-9
                seen[j][str(k) if k<t else 'T']=a
        out[name]=seen[j]
    return out

def main(variant,*rules):
    checks=compare()
    print('tests',checks,flush=True)
    fn=ROOT/f'rank2/evidence/menu_{variant}.json'
    z=json.loads(fn.read_text());m=metadata()
    data={d.key:d for d in samples('assess',variant,m)}
    dest=Path(os.environ['RANK_PRIVATE'])
    runs={};total=time.monotonic()
    for k,rec in z['panels'].items():
        start=time.monotonic()
        p=panel(data[k],rec,rules)
        save(dest/('block'+str(len(runs))+'.json'),p)
        print('panel',k,len(rules),max(q['iterations'] for s in p.values() for q in s.values()),
               round(time.monotonic()-start,2),flush=True)
        runs[k]=p
    stats={}
    for r in rules:
        for a in ['2','4','8','T']:
            v=[d[r][a] for d in runs.values()]
            z0={x:float(np.mean([b[x] for b in v])) for x in
                ['oracle','upper','history','grade','mix','share_loss','target_loss','needed']}
            z0['impossible']=sum(b['needed']>1.e-6 for b in v)
            z0['losing']=sum(b['history']>b['grade']+1.e-6 for b in v)
            stats.setdefault(r,{})[a]=z0
    report=dict(checks=checks,job=os.environ['SLURM_JOB_ID'],variant=variant,base=sha(fn),summary=stats,
        panels=runs,code={x:sha(ROOT/'rank2'/x) for x in ['flow.py','flow_price.py','menu.py','price_dev.py']})
    save(dest/f'price_{variant}.json',report)
    print('PASS',variant,len(runs),time.monotonic()-total)
if __name__=='__main__':main(*sys.argv[1:])
