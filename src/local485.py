"""Read locked 469 and 473 generations. Measure agreement with all 60 possible local conventions."""
from align485 import ROOT,OUT,LOCK,files,read,write,load,sha,Path,os
from grade469 import EVAL,index,WORLDS,code,REF,PUB,sig,solve_world
from seal469 import verify,dest
from zephyr473 import OUT as ALT,paths as previous
from querystats import dump,csvfile
from collections import Counter,defaultdict
import numpy as np,csv
def matrix(reward):
    mat=np.asarray(reward,dtype=float);k=len(mat)
    assert mat.shape==(k,k)and k>1 and np.all((mat==0)|(mat==1))
    a=mat.diagonal()
    b=mat.mean(1);wrong=(mat.sum(1)-a)/(k-1)
    x=mat.mean(0)
    h=Counter(tuple(c)for c in mat.T)
    d=1-sum((m/k)**2 for m in h.values())
    assert np.isclose(b.mean(),x.mean())and np.allclose(a-b,(a-wrong)*(k-1)/k)
    assert abs((a-b).mean())<=d+1.e-10
    return dict(matched=a,independent=b,other=wrong,value=a-b,diversity=np.full(k,d))
def exercise():
    rng=np.random.default_rng(485)
    for k in (2,6,60):
        y=matrix(np.eye(k));assert np.isclose(y['value'].mean(),1-1/k)
        assert matrix(np.ones((k,k)))['value'].mean()==0
        for _ in range(80):
            a=rng.integers(0,2,(k,k));v=matrix(a)
            assert np.isclose(v['independent'].mean(),a.mean())
            assert np.isclose(v['other'].mean(),a[~np.eye(k,dtype=bool)].mean())
def roster():
    x=read(LOCK);assert x['files']==files()
    reg={'binder':x['programs']};locations={}
    for model in ('7','1','zd'):
        if model=='zd':
            z=read(ALT/'seal.json');p=ALT/'responses.json'
            assert z['files']==previous()and z['digest']==sha(p)
            gen=read(p);folder=ALT
        else:gen=verify(model);folder=dest(model)
        locations[model]=folder
        for k,v in gen.items():reg[model+'_'+k]={u:r['sql']for u,r in v.items()}
    return reg,locations
def main():
    exercise();z=load();cases,locations=roster()
    ref=read(REF);assert ref['public']==sha(PUB)and ref['files']==sig()
    target={(x['family'],x['side']):tuple(x['truth'])for x in ref['answers'].values()if x['pos']in (0,2)}
    folder=OUT/'local';folder.mkdir(exist_ok=True)
    data=defaultdict(list);records=[];count=0
    for d in EVAL:
        fs=[index(d,i)for i in range(30)]
        goals=[target[f,j]for f in fs for j in (0,1)]
        assert len(set(goals))==len(goals)==60
        labels={a:j for j,a in enumerate(goals)}
        uu={v:[code(f,v+str(j))for f in fs for j in (0,1)]for v in 'UL'}
        cols={k:[by[u]for v in uu.values()for u in v]for k,by in cases.items()}
        assert len({z['rows'][u]['prompt'].split('\n\nCurrent task:\n')[1]for row in uu.values()for u in row})==1
        queries=list(dict.fromkeys(q for v in cols.values()for q in v))
        states=[]
        for t in range(WORLDS):
            y=solve_world(d,t,queries)
            states.append({q:r[1][1]if r[1]else None for q,r in y.items()})
            count+=len(queries)-int(None in queries)
        pred={q:tuple(y[q]for y in states)for q in queries}
        ids={q:labels.get(a,-1 if None in a else -2)for q,a in pred.items()}
        for actor,v in cols.items():
            for j,tag in enumerate('UL'):
                q=v[60*j:60*j+60];act=np.array([ids[r]for r in q])
                reward=np.arange(60)[:,None]==act
                m=matrix(reward)
                assert np.isclose(m['independent'].mean(),(act>=0).mean()/60)
                hist=Counter(q);legal=[a for a in set(act)if a>=0]
                m.update(valid=(act!=-1),plausible=(act>=0),other_rule=(act>=0)&(act!=np.arange(60)),
                    other_result=act==-2,invalid=act==-1,distinct=np.full(60,len(legal)),
                    sql_diversity=np.full(60,1-sum((i/60)**2 for i in hist.values())))
                assert np.all(m['matched']+m['other_rule']+m['other_result']+m['invalid']==1)
                records.append(dict(domain=d.entity,actor=actor,mode=tag,**{k:v0.mean()for k,v0 in m.items()}))
                for f,r in m.items():data[actor,tag,f].extend(r)
        print('scored',d.entity,len(queries),flush=True)
    csvfile(folder/'domains.csv',records)
    by=defaultdict(list);table=[];proof={}
    for model,loc in locations.items():
        files0=read(loc/'graded.json')['files']
        assert files0['seeds.csv']==sha(loc/'seeds.csv')
        proof[model]=sha(loc/'graded.json')
        for row in csv.DictReader((loc/'seeds.csv').open()):
            key=model+'_'+row['run'if model=='zd'else'arm']
            for tag in 'UL':
                assert np.isclose(np.mean(data[key,tag,'matched']),float(row[tag+'_accuracy']))
                assert np.isclose(np.mean(data[key,tag,'valid']),float(row[tag+'_valid']))
    for a in cases:
        name=a if a=='binder'else a[:-4]
        for t in 'UL':
            y={k:np.array(v,dtype=float)for (actor,s,k),v in data.items()if actor==a and s==t}
            table.append(dict(actor=a,mode=t,**{k:float(v.mean())for k,v in y.items()}))
            for k,v in y.items():by[name+'_'+t+'_'+k].append(v)
    csvfile(folder/'actors.csv',table)
    effects={k:np.stack(v).mean(0)for k,v in by.items()}
    for name in list(effects):
        if '_M_' in name:effects[name.replace('_M_','_M-D_')]=effects[name]-effects[name.replace('_M_','_D_')]
    patterns=np.tile(np.repeat(np.arange(30),2),4)
    dump(folder,'effects',patterns,np.ones(240,bool),effects)
    print('verified',len(cases),count,write(folder/'graded.json',dict(code=sha(Path(__file__)),lock=sha(LOCK),source=proof,
                  executions=count,files={q.name:sha(q)for q in sorted(folder.glob('*.csv'))})))
if __name__=='__main__':
    os.umask(0o077);main()
