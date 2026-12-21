"""Development sensitivity over three disjoint windows after one adaptation at 32."""
import sqlite3,os,csv,itertools,collections
import trend564 as stats
from trend564 import ROOT,Path,load,put,sha,hx,write,np
OUT=ROOT/'results/program/668'
FIX={'658':{'olmo7':'7850618','olmo1':'7850620'},'661':{'olmo7':'7850182','olmo1':'7850183'}}
def stream(src,m,receipt):
    seen=set();records={};keys=[];evidence={}
    for at in (32,64,96):
        d=ROOT/'results/program'/src/m/receipt/str(at)/'fixed'
        z=load(d/'checked.json');a=z['args']
        assert a['k']==32 and a['at']==at and a['fitted']==receipt and a['m']==m
        assert sha(d/'cases.csv')==z['files']['cases']
        evidence[str(d.relative_to(ROOT))]=sha(d/'checked.json')
        group=set()
        for r in csv.DictReader((d/'cases.csv').open()):
            if r['tag']=='lag':continue
            k=r['case'];assert k not in seen
            group.add(k)
            v=r['update']
            tags=[r['tag']]
            if at==32 and r['tag']=='live':tags.append('frozen')
            for tag in tags:
                key=(v,tag,k);assert key not in records
                records[key]=dict(r,at=at)
        seen.update(group);keys.extend(sorted(group))
    assert len(keys)==(252 if src=='658'else 168)
    assert len(records)==len(keys)*3*(13 if src=='658'else 7)
    return records,keys,evidence
def run():
    summaries=[];effects=[];evidence={}
    for src,models in FIX.items():
        for m,receipt in models.items():
            r,ids,refs=stream(src,m,receipt)
            evidence.update(refs)
            variants=sorted(set((u,t)for u,t,k in r))
            for block in ('complete','change','unique'):
                if block=='complete':keys=ids
                elif block=='change':keys=[k for k in ids if r['N','plain',k]['at']!=32]
                else:keys=[k for k in ids if not int(r['N','live',k]['exact'])]
                groups=[r['N','plain',k]['room']for k in keys]
                W,omit=stats.plan(groups,10668)
                base=dict(source=src,model=m,block=block,n=len(keys),rooms=len(set(groups)))
                value={}
                for u,t in variants:
                    def vals(field):return np.array([int(r[u,t,k][field]) for k in keys])
                    B=value[u,t]=vals('win')
                    summaries.append(dict(**base,update=u,tag=t,**{field:int(vals(field).sum())for field in
                       ('win','routine','joint','item','place','inputs','outputs','steps','at15','exact','missed','falsewin')}))
                diffs={}
                for n in ('24','96'):
                    M,L,X=[c+n for c in 'MLX']
                    P=value[M,'plain'];R=value[L,'live'];H=value[M,'live'];D=value[L,'plain']
                    diffs.update({s+n:v for s,v in dict(matched=R-P,interaction=R-H-D+P,
                       retire=R-D,introduce=H-P,mixture=value[X,'plain']-P,
                       refresh=R-value[L,'frozen'],no_update=value['N','live']-P,
                       overlap=np.maximum(P,R)-P).items()})
                    if src=='658':
                        T=value['T'+n,'live'];F=value['F'+n,'live']
                        diffs.update({s+n:v for s,v in dict(past=T-P,rerender=R-T,fixed=F-P,
                          refreshPast=T-value['T'+n,'frozen'],refreshFixed=F-value['F'+n,'frozen']).items()})
                mat=np.stack(list(diffs.values()),axis=1)
                lo,hi=np.quantile(W@mat,[.025,.975],axis=0);drop=omit@mat
                for j,(name,y) in enumerate(diffs.items()):
                    effects.append(dict(**base,contrast=name,net=int(y.sum()),estimate=y.mean(),lo=lo[j],hi=hi[j],
                        pos=int((y>0).sum()),neg=int((y<0).sum()),min=drop[:,j].min(),max=drop[:,j].max()))
                    if block=='complete'and name in ('matched96','interaction96','refresh96','past96','rerender96'):
                        print(m,src,name,int(y.sum()),int((y>0).sum()),int((y<0).sum()),*[round(100*x,2)for x in (y.mean(),lo[j],hi[j])])
    OUT.mkdir(parents=True,exist_ok=False)
    files={k:write(OUT/(k+'.csv'),v)for k,v in [('summary',summaries),('effects',effects)]}
    print('verified',put(OUT/'verified.json',dict(job=os.environ['SLURM_JOB_ID'],files=files,sources=evidence,
        code=sha(Path(__file__)),bootstrap=sha(Path(stats.__file__)),resamples=stats.K)))
if __name__=='__main__':
    os.umask(0o077);run()
