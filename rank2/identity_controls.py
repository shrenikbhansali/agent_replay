"""Identity sensitivity to weighting, availability, families and post-score filters."""
from pathlib import Path
import json,os,sys,re
import numpy as np
from rank2.identity_data import Table,read,ROOT,DIR,SOURCES,LOCK,sha
from rank2.identity_fit import pair,order_digest
from rank2.identity_verify import TARGET,proof,Shared
from rank2.identity_assess import strata
from rank2.mt_eval import top,choose,group_weights
from rank2.mt_inference import interval
from rank2.menu import primary,historical,offsets
from rank2.mt_filters import serve
from rank2.decision import save

CONFIG=ROOT/'prereg/rank2_identity_controls.md'
R=['History','Pair','PairOffset','Full']
def refit(a,b,v=None):
    if v is None:v=a.w
    from rank2.mt_eval import Calibrator
    j=int(choose(np.array([Calibrator(a.scores[:,:,i],a.y).optimize(v[None])[0][0]
                 for i in range(len(a.judges))])))
    f=int(choose(v@np.einsum('ntj,nt->nj',top(a.scores),a.y)))
    h=int(choose(v@a.y))
    s=primary(a.scores,a.y,b.scores,v,dict(Pair=j,Full=f),extra=False)[0]
    return np.stack([s[k] for k in R],axis=2),dict(P=a.judges[j],F=a.judges[f],H=a.systems[h])
def subset(table,systems,judges):
    return Table(table.name,table.task,[table.systems[i] for i in systems],[table.judges[j] for j in judges],
        table.ids,table.groups,table.scores[:,systems,:][:,:,judges],table.y[:,systems])
def reduce(v,points,names):
    assert len(points)==len(v.w) and len(names)==points.shape[1]
    u=v.reduce(points)
    return {k:(u.value[i],u.draw[:,i]) for i,k in enumerate(names)}
def four(v,y,p):
    g=np.einsum('ntj,nt->nj',p,y*100)
    return reduce(v,np.column_stack([g,g[:,0]-g[:,1],g[:,2]-g[:,1],g[:,3]-g[:,1],g[:,2]-g[:,0]]),
                  R+['H-P','O-P','F-P','O-H'])
def evaluate(a,b,z,base):
    Y=b.y
    assert a.desc()==z['history'] and dict(b.desc(),labels=None)==z['future']
    w=b.w;v=base.view(b,w)
    s=primary(a.scores,a.y,b.scores,a.w,z['choices'])[0]
    assert {k:order_digest(x) for k,x in s.items()}==z['orders'], (b.name,[k for k,x in s.items() if order_digest(x)!=z['orders'][k]])
    main=np.stack([s[k] for k in R],axis=2)
    votes=top(main)
    res={'Primary':four(v,Y,votes)}
    extra={}
    forced=np.full(len(w),1./len(w));u=base.view(b,forced)
    res['UniformItems']=four(u,Y,votes)
    uniform,ids=refit(a,b,np.full(len(a.y),1./len(a.y)))
    res['UniformRefit']=four(u,Y,top(uniform))
    extra['UniformRefit']=ids
    mask=(s['History']> -4)
    res['Shortlist']=four(v,Y,serve(main,mask))
    ties=s['Pair']==s['Pair'].max(1,keepdims=True)
    prob=serve(main[:,:,:1],ties)[:,:,0]
    assert np.max(abs(prob.sum(1)-1.))<1.e-10 and (prob>0).sum()==len(Y)
    p0=votes.copy();p0[:,:,1]=prob
    res['HistoricalTies']=four(v,Y,p0)
    extra['ties']=dict(mean=float(w@ties.sum(1)),any=float(w@(ties.sum(1)>1)),includesH=float(w@ties[:,z['system']]),
                       strict_leave=float(1-w@ties[:,z['system']]))
    def smaller(key,sys=None,judges=None):
        if sys is None:sys=list(range(len(a.systems)))
        if judges is None:judges=list(range(len(a.judges)))
        if len(sys)<8 or not judges:raise ValueError((key,len(sys),judges))
        c,d=subset(a,sys,judges),subset(b,sys,judges)
        scores,ids=refit(c,d)
        res[key]=four(v,d.y,top(scores))
        extra[key]=dict(**ids,systems=c.systems,judges=c.judges)
    if a.task=='w26':
        from rank2.w26_filter import read as masks
        m=masks(b)
        for mode,eligible in m.items():res['Gate/'+mode]=four(v,Y,serve(main,eligible))
        use=m['blank'].all(1)
        if len(set(b.groups[use]))>=2:
            d=b.subset(use)
            res['NoBlankRows']=four(base.view(d,d.w),Y[use],votes[use])
        extra['NoBlankRows']=dict(n=int(use.sum()),components=len(set(b.groups[use])))
        subset7=[i for i,k in enumerate(a.judges) if not k.isdigit()]
        subset3=[i for i,k in enumerate(a.judges) if k=='873002' or k.startswith('xcomet_')]
        assert len(subset7)==7 and len(subset3)==3
        smaller('Named',judges=subset7);smaller('COMET',judges=subset3)
        remove='Gemma|GoogleTranslate|Gemini|Qwen|Cohere|Command|Tiny Aya'
        smaller('VisibleFamilies',[i for i,k in enumerate(a.systems) if not re.search(remove,k,re.I)])
    if a.task in ['livecodebench','mmlupro']:
        from rank2.rbench_bank import cohort
        small=cohort()
        smaller('Common20',[i for i,k in enumerate(a.systems) if k in small])
        remove='Llama|Qwen'
        smaller('VisibleFamilies',[i for i,k in enumerate(a.systems) if not re.search(remove,k,re.I)])
        smaller('ExtendedFamilies',[i for i,k in enumerate(a.systems) if not re.search(
            remove+'|Nemotron|OpenThinker|DeepHermes|Cogito',k,re.I)])
        smaller('Skywork',judges=[0,1,2])
        # A one-judge class leaves no policy selection. Force P=F to Tulu.
        j=3;assert a.judges[j]=='tulu'
        zz=primary(a.scores,a.y,b.scores,a.w,dict(Pair=j,Full=j),extra=False)[0]
        res['Tulu']=four(v,Y,top(np.stack([zz[k] for k in R],axis=2)))
    for name,q in res.items():
        if name=='Primary':continue
        for k in list(q):
            x,g=q[k];x0,g0=res['Primary'][k]
            q[k+' vs Primary']=(x-x0,g-g0)
    return res,extra

def combine(cases,weight):
    keys=list(weight)
    common=set.intersection(*(set(cases[k]) for k in keys))
    w=np.array(list(weight.values()));w/=sum(w)
    out={}
    for name in sorted(common):
        out[name]={}
        for key in cases[keys[0]][name]:
            vals,sims=zip(*(cases[x][name][key] for x in keys))
            out[name][key]=dict(grade=float(w@vals),ci=interval(w@np.array(sims)))
    return out
def main():
    proof()
    base=Shared()
    parts={};extras={};cases={}
    for src in SOURCES:
        pairs=read(src,True)
        z=json.loads(LOCK[src].read_text())['panels']
        for k,(a,b) in sorted(pairs.items()):
            cases[k],extras[k]=evaluate(a,b,z[k],base)
            parts[k]=dict(task=b.task)
            print('computed',k,flush=True)
    z=dict(job=os.environ['SLURM_JOB_ID'],plan=sha(CONFIG),proof=sha(TARGET),code=sha(Path(__file__)),
        filters=sha(DIR/'w26_filter.json'),extra=extras,
        panels={k:combine(cases,{k:1.}) for k in cases},
        summary={name:combine(cases,w) for name,w in strata(parts).items()})
    save(Path(os.environ['RANK_PRIVATE'])/'identity_controls.json',z)
    print('PASS',len(parts))
if __name__=='__main__':main()
