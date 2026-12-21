"""Unknown-cap estimators and exact risk controls. See notes 79,81.

Stored MSEs are in proportions. Standard errors measure only numerical
integration. Panel groups 7 and 13 are aggregate targets over 7 equally
sized blocks with independent randomizations.
"""
import math,sys
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import batches
import batch_moments as bm
import stats_io as io
import dense,reserve,panel_risk as risk
from panel_report import verified
from functools import lru_cache

NAMES=['new','reverse','transfer','increment','wmt25','7','13','mig','eager']
TAG='rounds'
REPS=65536


@dataclass
class Panel:
    group:str
    number:int
    family:str
    dataset:str
    W:int
    n:int
    cells:tuple
    prior:list
    source:str

    def identity(self):
        return dict(group=self.group,panel=self.number,family=self.family,dataset=self.dataset,
                 source=self.source,histogram=' '.join(map(str,self.cells)))


def panels(name):
    if name in NAMES[:5]:
        prior='sentiment/integrated.csv'
        alias='new' if name=='reverse' else name
        rows=[r for r in io.csv_rows(io.RES/prior) if r['study']==alias and r['percent']=='0'
              and int(r['swap'])==int(name=='reverse')]
        for i,((model,dataset),q) in enumerate(io.group(rows,['family','dataset']).items()):
            r,=[v for v in q if v['method']=='pathak']
            n,m,t=[int(r[k]) for k in ['n','m','t']]
            assert int(r['B'])==0
            rename={'pathak':'quota','difference':'batch','pair':'uniform'}
            old=[]
            for item in q:
                tag=item['method']
                if tag in ('kremers','uncorrected') or tag.startswith('screen_'):continue
                if tag.startswith('adaptive_'):tag=tag.replace('adaptive_','twobatch_')
                if tag in ('adaptive','plug','sigma','q99','qn'):tag='pilot64_'+tag
                old.append((rename.get(tag,tag),[float(item['mse'])],float(item['se'] or 0)))
            yield Panel(name,i,model,dataset,1,n,(m-t,t),old,prior)
    else:
        transfer=name in ['mig','eager']
        folder,tag,rows=verified('migration' if transfer else name)
        prior=f'{folder}/risk_{tag}.csv'
        older=io.csv_rows(io.RES/prior)
        if name=='eager':
            rows=rows[:2]+[r for r in io.csv_rows(io.RES/'stability/cases.csv') if r['variant']=='A']
            prior='stability/risk.csv'
            older=[r for r in io.csv_rows(io.RES/prior) if r['variant']=='A']
            assert len(rows)==4
        for i,row in enumerate(rows):
            n,m,c,t,u,_=risk.from_record(row)
            cells=tuple(map(int,c[[7,3,5,1]]))
            assert sum(cells)==m and t==(cells[1]+cells[3],cells[2]+cells[3])
            for W in ([2,20] if transfer else [2]):
                old=[]
                for item in older:
                    if int(item['charge'])!=W or int(item['panel'])!=i or int(item['strict']):continue
                    tag=item['method']
                    if tag=='split' or tag.startswith('screen_'):continue
                    old.append((tag,[float(item['T1']),float(item['T2'])],0.))
                yield Panel(name,i,'migration' if transfer else 'olmo'+name,row.get('dataset','amazon'),W,n,
                          cells,old,prior)


def run(name):
    records=[]
    for trial in panels(name):
        n,W=trial.n,trial.W
        idx=NAMES.index(name)
        if name=='eager' and trial.number<2:idx=NAMES.index('mig')
        seed=[79111,idx,trial.number,W]
        results=bm.summarize(n,trial.cells,W,REPS,seed)
        first=[r for r in results if r['method']=='four']
        t=np.asarray([r['t'] for r in first]);m=sum(trial.cells)
        r=batches.rate(m/n,t/max(m,1),n,W)
        s=min(n-W,max(1,int(n/(1+W*m/n*r))))
        j=(n-s)//W
        exact=[float(dense.screen(n,k,m,s,j)) for k in t]
        trial.prior.append(('oracle_rate',exact,0.))
        for method,val,se in trial.prior:
            assert len(val)==len(first)
            for side,v in enumerate(val):
                results.append(dict(n=n,W=W,side=side+1,m=m,t=t[side],method=method,mse=v,se=se,pp=100*math.sqrt(v),
                        bias=0.,bias_se=0.))
        # Independent consistency checks on the inherited controls and new price calculations.
        for side,v in enumerate(t,1):
            old={r['method']:r for r in results if r['side']==side}
            exact=reserve.coefficients(n,W,m)
            x=v/max(1,m)
            assert abs(exact['A']*x*x+exact['B']*x*(1-x)-old['reserve']['mse'])<1e-13
            assert abs(risk.srs(n,[v],n//(1+W))[0]-old['uniform']['mse'])<1.e-12
            check=risk.quotas(n,m,np.array([[v]]),W)
            assert abs(old['quota']['mse']-check['mse'][0,0])<1.e-13
            assert len(old)*len(first)==len(results)
        print('checked',name,trial.number,trial.dataset,W,n,m,t.tolist(),flush=True)
        records.extend(dict(**trial.identity(),**r) for r in results)
    io.write(f'{TAG}/replay_{name}.csv',records)


def summarize(paths):
    rows=[r for q in paths for r in io.csv_rows(io.RES/f'{TAG}/replay_{q}.csv')]
    mc=[dict(r,group=r['group']+'_mc') for r in rows if r['group']=='mig' and int(r['panel'])<2]
    summary=[]
    for (group,W,tag,side),block in io.group(rows+mc,['group','W','method','side']).items():
        tables=len(block)
        assert len(set(r['panel'] for r in block))==tables
        pooled=group in ('7','13')
        div=tables**2 if pooled else tables
        v=np.asarray([float(r['mse']) for r in block])
        se=np.asarray([float(r['se']) for r in block])
        if tag in ('two','three') and pooled:
            bias=np.asarray([float(r['bias']) for r in block])
            q=np.asarray([float(r['bias_se']) for r in block])
            u=(sum(v)+sum(bias)**2-sum(bias*bias))/div
            # Triangle bound on the SD by block, retaining within-block dependence.
            sd=math.sqrt(sum((se+2*abs(sum(bias)-bias)*q)**2)+2*(sum(q*q)**2-sum(q**4)))/div
        else:
            u=sum(v)/div;sd=math.sqrt(sum(se*se))/div
        pp=100*math.sqrt(max(0.,u))
        status=dict(group=group,W=W,method=tag,side=side,tables=tables,mse=u,se=sd,pp=pp,
                   mcse_pp=50*sd/math.sqrt(u) if u>0 else 0.)
        for k in ['cost','dense','r','missing','share_partial']:
            if all(r.get(k) for r in block):status[k]=np.mean([float(r[k]) for r in block])
        summary.append(status)
    maxima=[]
    for (group,W),block in io.group(summary,['group','W']).items():
        best={}
        for (method,),entries in io.group(block,['method']).items():
            best[method]=max(entries,key=lambda x:x['pp'])
        for r in best.values():
            out=dict(r)
            for name in ['quota','uniform','reserve','oracle_screen','oracle_rate','fixed_fit','rolling_fit']:
                out['to_'+name]=r['pp']/best[name]['pp'] if best[name]['pp'] else None
            maxima.append(out)
        print(group,W,[(method,round(best[method]['pp'],6)) for method in
              ['uniform','quota','reserve','two_centered','three_centered','four','rolling_fit','oracle_screen']])
    label='' if paths==NAMES else '_partial'
    for path,values in [('average',summary),('max',maxima)]:
        io.write(f'{TAG}/{path}{label}.csv',values)


if __name__=='__main__':
    targets=sys.argv[1:]
    if targets[0]=='merge':
        summarize(targets[1:] if len(targets)>1 else NAMES)
    else:
        for name in targets:run(name)
