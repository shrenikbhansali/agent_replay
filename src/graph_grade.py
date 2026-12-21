"""Cross frozen, learned and re-fitted priority policies with verified-graph training.

The collector supplies one-bit checks of complete plans. In this file reference labels enter only
the final metrics. 'joint' scores the top n tools followed by our path-then-tree wiring solver.
'first' instead scores the first feasible submitted plan, after filtering unconnected sets.
"""
import sys,time,argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from graph_priority import material,view,outcomes,summarize
from graph_engine import AREACODES,ROOT,read,sha,paths,load,references
from graph_store import recover,lexical,alternatives,logfile,OUT
from agent_signals import addresses,correct,problem
from api_bank import completed,verify
from api_report import save
MODES=('node','typed_tree')
# name, anchors, key rule, amplitude, absolute shared cost, absolute memory cost, shared bound
POLICIES=[('global',0,'query',0.,1.,0.,2.),
          ('joint64',64,'query',.5,1.,.5,2.),
          ('random64',64,'hash',.5,1.,.5,2.),
          ('local64',64,'query',.5,0.,.5,0.)]
MEASURE=[('free',0,'query',0.,0.,0.,np.inf),
         ('bounded',64,'query',.5,0.,0.,np.inf)]
def snapshot(m,a,method,plans,seed=279,tag='a',src='both',version='t'):
    area=AREACODES[a];key=f'{m}_{a}_{method}_{src}_{version}_{seed}'
    d=completed(f'g279_{key}_{tag}')
    hashes=verify(d,[s+'.py'for s in ('lmcore','graph_train','graph_tasks','graph_split','graph_public','graph_cycles',
                         'short_walks','graph_store','agent_signals','skill_pressure','skill_prior','solver_data')])
    for n in ('279_cycles_pre.md','279_cycles_implementation.md'):
        assert hashes[n]==sha(ROOT/'notes'/n)==sha(d/'code'/n)
    meta=read(d/'done.json');args=read(d/'args.json')
    for k,v in dict(model=m,area=a,method=method,seed=seed).items():
        assert args[k]==meta[k]==v
    assert args['tag']==tag and args['collector']==src and args['version']==version and args['lr']==3e-5
    assert meta['code']==key
    profile=OUT/f'study279_{key}.json'
    record=logfile(m,a,src)
    log=read(profile)
    assert log['log']==sha(record)and len(log['batches'])==meta['counts']['steps']==96
    assert meta['files']=={f.name:sha(f)for f in paths(area)+[profile,record]}
    assert meta['scores']==sha(d/'scores.npy')and meta['adapter']==sha(d/'adapter'/'adapter_model.safetensors')
    assert meta['loss']==sha(d/'loss.npy')and meta['train_l2']>0
    loss=np.load(d/'loss.npy');assert len(loss)==96 and np.isfinite(loss).all()
    data=load(area)
    keys=[k for k in data if k[0]=='dev'or k[1]in plans]
    assert meta['keys']==[list(k)for k in keys]
    assert len(meta['shapes'])==len(keys)
    vals=np.load(d/'scores.npy')
    assert np.isfinite(vals).all()and vals.ndim==1
    out={};ptr=0
    for k,n in zip(keys,meta['shapes']):
        assert n==len(data[k]['menu'])
        out[k[1]]=vals[ptr:ptr+n*n].reshape(n,n).astype(float);ptr+=n*n
    assert len(out)==len(keys)and ptr==len(vals)
    stats=dict(job=d.name.split('_')[-1],l2=meta['train_l2'],time=meta['wall'],peak=meta['peak'],
      begin=float(loss[:16,0].mean()),end=float(loss[-16:,0].mean()),**meta['counts'])
    return out,stats
def assignments(bs,plans):
    return {key:addresses(plans,bs,*key) for key in dict.fromkeys((v[1],v[2]) for v in POLICIES+MEASURE)}
def learn(raw,probs,book,policy,stats=None):
    m,n,kind,B,c,r,R=policy
    adr=book[n,kind]
    fits=[]
    for law,p in probs.items():
        fit=p.flow(raw,adr,B,margin=.5,price=c,read=r,R=R)
        if stats is not None:
            stats.append(dict(controls=m,law=law,**p.statistics(raw,fit)))
        fits.append(fit)
    return adr,fits
def raw_outcomes(b,r,raw):
    base=outcomes(b,r,raw)
    solved=cost=0
    for z,g,law in alternatives(b,raw):
        cost+=1
        if z==r['nodes']and g==r['links']:
            solved=1;break
    assert cost<=8
    base.update(first=int(solved and cost==1),two=int(solved and cost<=2),
                four=int(solved and cost<=4),solved=solved,cost=cost,feasible=int(cost>0))
    assert base['joint']<=base['first']<=base['two']<=base['four']<=base['solved']
    assert base['jointtree']<=base['solved']
    return base
def audit(d,refs,raw,policy):
    adr,fits=policy
    return [raw_outcomes(b,refs[u],correct(b,raw[u],adr,fits))for u,b in d.items()]
def checks(dev,y):
    seen=set();groups=[]
    for u,b in dev.items():
        r=y[u]
        assert not u in seen
        groups.append(dict(uid=u,toolset=r['group'],wiring=r['graph'],size=b.n,kind=r['kind']))
        seen.add(u)
    return groups
def grade(m,a,methods,seed=279,tag='a',src='both',version='t'):
    tic=time.monotonic()
    area=AREACODES[a];bs,vals,dev=material(m,a)
    plans=recover(m,a,src)
    assert set(plans)<=set(bs)and set(plans).isdisjoint(dev)
    bs={u:b for u,b in bs.items()if u in dev or u in plans}
    assert len(bs)==len(dev)+len(plans)
    probs={k:problem(bs,plans,k)for k in MODES}
    book=assignments(bs,plans)
    lex={u:lexical(b,area)for u,b in bs.items()}
    neutral=book[0,'query'],[]
    frozen={}
    def processed(v,base):return {u:view(b,v[u],lex[u],base)for u,b in bs.items()}
    for base in ('raw','blend'):
        raw=processed(vals,base)
        frozen[base]={p[0]:learn(raw,probs,book,p)for p in POLICIES[:2]}
    y=references(area,'dev',dev);labels=checks(dev,y)
    for method in methods:
        signals=[];agg=[];records=[]
        common=dict(model=m,area=a,src=src,version=version,seed=seed,tag=tag,method=method)
        prefix=f'grade279_{m}_{a}_{method}_{src}_{version}_{seed}_{tag}_'
        if method=='base':
            initial,stats=vals,{}
        else:
            initial,stats=snapshot(m,a,method,plans,seed,tag,src,version)
            save(OUT/(prefix+'verified.csv'),[dict(**common,**stats)])
        for base in (['raw','blend','lex']if method=='base'else ['raw','blend']):
            current=processed(initial,base);meta=dict(**common,base=base)
            measures=[];sets={'none':neutral}
            if method!='base':sets.update({'old_'+k:q for k,q in frozen[base].items()})
            for p in POLICIES+MEASURE:
                pol=learn(current,probs,book,p,measures)
                if p in POLICIES:sets[p[0]]=pol
            signals.extend(dict(**meta,**row)for row in measures)
            for kind,policy in sets.items():
                lab=dict(**meta,controls=kind)
                entries=audit(dev,y,current,policy)
                metrics=summarize(entries)
                agg.append(dict(**lab,**metrics))
                records.extend(dict(**lab,**r,**j)for r,j in zip(labels,entries))
                if kind in ('none','global','joint64','old_joint64'):
                    print(m,a,method,base,kind,*[round(metrics[k],4) for k in ('joint','nodes','path','first','four','solved','cost')],
                          round(time.monotonic()-tic,2),flush=True)
        for key,values in zip(('fit','cases','summary'),(signals,records,agg)):
            save(OUT/(prefix+key+'.csv'),values)
        print('verified',prefix,len(records),len(agg),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['1','7'])
    p.add_argument('area',choices=AREACODES)
    p.add_argument('methods',nargs='+')
    p.add_argument('--seed',type=int,default=279)
    p.add_argument('--tag',default='a')
    a=p.parse_args()
    grade('olmo'+a.model,a.area,a.methods,a.seed,a.tag)

