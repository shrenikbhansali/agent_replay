"""Standalone evaluator for 469 and matched program submissions. No training imports it."""
from board469 import ROOT,load,read,sha,write,EVAL,index,WORLDS
from world465 import REF,PUB,taxonomy
from check465 import sig
from grade469 import VAR,code,describe
from grade461 import mean,diff
from querystats import csvfile,dump
from seal466 import solve_world
from pathlib import Path
import numpy as np,sys,itertools,collections,os
def execute(cases):
    docs=load();answers=read(REF)
    assert answers['public']==sha(PUB)and answers['files']==sig()
    goal={(z['family'],z['side']):tuple(z['truth'])for z in answers['answers'].values()if z['pos']in (0,2)}
    keys=list(cases)
    assert all(set(cases[k])==set(docs['ids'])for k in keys)
    queries=[[cases[k][u]['sql']for u in docs['ids']]for k in keys]
    count=0;families=[];domains=[];patterns=[]
    out=np.full((len(keys),120,8),-2,np.int8)
    fp=np.full_like(out,-1,dtype=np.int32);weak=np.zeros_like(out,dtype=np.int8)
    for dom in EVAL:
        fam=[index(dom,i)for i in range(30)]
        ids=[code(f,c)for f in fam for c in VAR]
        assert all(docs['rows'][u]['db']==dom.entity for u in ids)
        qs=list(dict.fromkeys(cases[k][u]['sql']for u in ids for k in keys))
        world=[]
        for j in range(WORLDS):
            t=solve_world(dom,j,qs)
            world.append({q:(entry[1][1] if entry[1]else None)for q,entry in t.items()})
            count+=len(qs)-int(None in t)
        signatures={q:tuple(g[q]for g in world)for q in qs}
        idx={}
        for i,f in enumerate(fam):
            assert goal[f,0]!=goal[f,1]
            for v,key in enumerate(VAR):
                u=code(f,key)
                for k,a in enumerate(keys):
                    z=signatures[cases[a][u]['sql']]
                    r=(k,len(families),v)
                    weak[r]=int(z[0]==goal[f,int(key[1])][0])
                    if None in z:out[r]=-1
                    else:
                        fp[r]=idx.setdefault(z,len(idx))
                        out[r]=0 if z==goal[f,0]else 1 if z==goal[f,1]else 2
            patterns.append(i);domains.append(dom.entity);families.append(f)
        print('executed',dom.entity,len(qs),flush=True)
    assert out.min()>=-1 and ((fp<0)==(out<0)).all()and len(families)==120
    return dict(arms=keys,out=out,weak=weak,fp=fp,ids=families,op=np.array(patterns),domain=domains,variants=VAR,count=count)
def summary(dst,raw,tags,pairs):
    z=raw['out'];t=raw['op'];per=[];by=collections.defaultdict(list);effects={};axes=[]
    for j,a in enumerate(raw['arms']):
        arm=tags[a]
        val=describe(z[j],raw['fp'][j],raw['weak'][j])
        # Cost-free semantic scores. Their means sum over the two implicit sides and the explicit counterfactuals.
        Y=z[j]==np.array([0,1,0,1,0,0,1,1])
        val['explicit_robust']=np.mean([Y[:,4]&Y[:,5],Y[:,6]&Y[:,7]],0)
        val['implicit_and_explicit']=Y[:,[0,1,4,5,6,7]].all(1).astype(float)
        val['both_and_conflict']=Y[:,[0,1,5,6]].all(1).astype(float)
        val['balanced']=.5*(val['U_accuracy']+val['conflict_accuracy'])
        val['balance_pairs']=.5*(val['U_both']+val['explicit_robust'])
        val['necessity_gap']=val['U_accuracy']-val['conflict_accuracy']
        val['E_contrast']=.5*(val['aligned_accuracy']+val['conflict_accuracy'])
        by[arm].append(val)
        per.append(dict(run=a,arm=arm,**{k:v.mean()for k,v in val.items()}))
    avg={k:mean(v)for k,v in by.items()}
    for a,x in avg.items():
        for j in range(6):
            ix=t//5==j
            axes.append(dict(arm=a,axis=taxonomy(j*5),**{k:v[ix].mean()for k,v in x.items()}))
        effects.update({a+'_'+k:v for k,v in x.items()})
    for a,b in pairs:effects.update({a+'-'+b+'_'+k:v for k,v in diff(avg[a],avg[b]).items()})
    csvfile(dst/'seeds.csv',per);csvfile(dst/'axes.csv',axes)
    for a in avg:print('policy',a,*(f'{k} {100*avg[a][k].mean():.2f}'for k in ('U_accuracy','U_both','conflict_accuracy','balanced','implicit_and_explicit')))
    return dump(dst,'all',t,np.ones(len(t),bool),effects)
def finish(dst,cases,tags,pairs,lock):
    assert not (dst/'graded.json').exists()
    raw=execute(cases)
    np.savez_compressed(dst/'cases.npz',**raw)
    summary(dst,raw,tags,pairs)
    print('graded',write(dst/'graded.json',dict(source=sha(Path(__file__)),ref=sha(REF),derived=sha(ROOT/'src/grade469.py'),
       lock=sha(lock),files={p.name:sha(p)for p in [dst/'cases.npz',*dst.glob('*.csv')]},executions=raw['count'])))
def test(s):
    import csv,tempfile
    from grade469 import verify,dest
    body=verify(s);p=dest(s)
    raw=execute(body)
    y=np.load(p/'cases.npz',allow_pickle=False)
    with tempfile.TemporaryDirectory()as d:
        pairs=list(('MD','XD','MX','DB','MB','XB'))
        scores=summary(Path(d),raw,{a:a[0]for a in body},pairs)
        z={x['contrast']:x for x in csv.DictReader((p/'all.csv').open())}
        for key,row in z.items():
            for f,v in scores[key].items():
                if f!='contrast':assert abs(v-float(row[f]))<1e-10,(key,v,row[f])
    for a in raw['arms']:
        for k in ['out','weak']:assert np.array_equal(y[k][list(y['arms']).index(a)],raw[k][list(raw['arms']).index(a)])
    print('validated',len(z),'comparisons and',len(raw['arms'])*960,'complete programs')
if __name__=='__main__':test(sys.argv[1])
