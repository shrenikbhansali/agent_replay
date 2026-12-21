"""Local BFCL static transfer check. Ordered exact values. No external calls, no imports of benchmark code."""
from bf_prompts import file,HOME,alias,requests
from api_data import ROOT,read,write,sha,dump,equal,parse
from api_bank import verify,completed,load_calls
from api_seeds import SEEDS,METHODS,identify
from api_replay import proof,state
from api_report import save
import json,sys,numpy as np
from collections import defaultdict
from itertools import chain
def judge(text,name,row,translation=None):
    try:w=parse(text)
    except (RecursionError,OverflowError,ValueError):return 0
    if name not in row['y']:return 0
    expected=row['y'][name]
    need=row['required'][name]
    if translation is not None:
        expected={translation[k]:v for k,v in expected.items()}
        need=[translation[k]for k in need]
    if not set(need)<=set(w)<=set(expected):return 0
    for k,values in expected.items():
        if k in w:
            if not any(equal(w[k],opt) for opt in values):return 0
        elif '' not in values:return 0
    return 1
def test():
    r=dict(y={'f':{'x':[11,12],'u':['',[1,2]]}},required={'f':['x']})
    assert judge('{"x":11}','f',r) and judge('{"u":[1,2],"x":12.0}','f',r)
    assert not judge('{"x":12,"z":0}','f',r)
    assert not judge('{"x":11,"u":[2,1]}','f',r)
    assert not judge('{"x":11,"x":11}','f',r)
    assert not judge('{"u":[1,2]}','f',r)
    assert judge('{"arg_1":11}','f',r,{'x':'arg_1','u':'arg_2'})
def load(model,mode,seed):
    dst=completed(f'bf273_olmo{model}_{mode}_{seed}')
    verify(dst,['bf_emit.py','bf_prompts.py','api_prompts.py','api_data.py','api_collect.py','api_rank.py',
          'api_seeds.py','lmcore.py','solver_student.py','solver_collect.py','api_replay.py','skill_prior.py'])
    stat=read(dst/'done.json')
    assert stat['subset']==sha(file('subset'))
    return dst,stat
def forecast(data):
    dst,z=load('7','rank',268)
    assert sha(dst/'scores.npy')==z['score']
    a=np.load(dst/'scores.npy')
    assert len(a)==sum(len(v['pages'])for v in data.values())
    ptr=0;out={}
    for u,x in data.items():
        keys=list(x['pages'])
        rank=np.argsort(-a[ptr:ptr+len(keys)],kind='stable')
        out[u]=[keys[i]for i in rank[:x['arity']]]
        ptr+=len(keys)
    assert ptr==len(a)
    return out
def evaluate(m,seed,tag,data,ys,plan):
    d,allruns=load(m,'emit',seed)
    p=d/tag
    z,rows=load_calls(p)
    assert z==allruns['runs'][tag]
    if tag!='base':
        code=identify(f'{m}-{tag}-{seed}')
        folder,bank,audit=state(code,3)
        assert sha(proof(code))==z['proof'] and sha(folder/'adapter_model.safetensors')==z['adapter']
    values={(r['uid'],r['policy']):r for r in rows}
    assert len(values)==len(rows)
    assert set(values)=={(u,mode)for mode,xs in requests()for u,_ in xs}
    out=[]
    for u,x in data.items():
        y=ys[u];correct=y['y']
        assert len(correct)==x['arity']
        columns=list(x['pages'])
        hit=int(set(correct)==set(plan[u]))
        sz=len(x['pages'])
        for mode in ('bare','page','opaque'):
            success=[]
            for name in sorted(correct):
                reply=values[(f'{u}-{columns.index(name)}',mode)]
                code=alias(u,name,x['pages'][name])if mode=='opaque'else None
                v=judge(reply['response'],name,y,code)
                success.append(v)
            joint=int(all(success))
            out.append(dict(uid=u,size=m,seed=seed,writer=tag,mode=mode,n=sz,arity=len(correct),
               group='|'.join(sorted(correct)),rank=hit,calls=sum(success)/len(success),arguments=joint,plan=joint*hit))
    return out
def groupby(rows,labels):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k]for k in labels)].append(r)
    return groups
def summary(rs):
    labels=['size','writer','mode'];out=[]
    for keys,rows in groupby(rs,labels).items():
        seed=set(r['seed']for r in rows)
        n=len({r['uid']for r in rows})
        assert n*len(seed)==len(rows)
        obj=dict(zip(labels,keys))
        obj.update(n=n,seeds=len(seed))
        for k in ('rank','calls','arguments','plan'):
            obj[k]=np.mean([r[k]for r in rows])
        out.append(obj)
        print(*keys,*(round(obj[k],4)for k in ('rank','calls','arguments','plan')),flush=True)
    return out
def contrasts(rs):
    out=[]
    for size in ('1','7'):
        xs=[r for r in rs if r['size']==size]
        for mode in ['bare','page','opaque']:
            stores={}
            for (wr,u),r in groupby([x for x in xs if x['mode']==mode],['writer','uid']).items():
                stores.setdefault(wr,{})[u]=np.mean([[v['arguments'],v['plan']]for v in r],0)
            for w,b in [('pair','base'),('pair','visible'),('pair','mix'),('blind','pair'),('target','pair'),('mix','visible')]:
                assert stores[w].keys()==stores[b].keys()
                delta=np.stack([stores[w][k]-stores[b][k]for k in stores[b]])
                rng=np.random.default_rng(273)
                boot=rng.integers(len(delta),size=(4000,len(delta)))
                lo,hi=np.quantile(delta[boot].mean(1),[.025,.975],axis=0)
                for i,k in enumerate(('arguments','plan')):
                    out.append(dict(size=size,mode=mode,first=w,second=b,metric=k,gap=delta[:,i].mean(),
                        lo=lo[i],hi=hi[i],up=int((delta[:,i]>0).sum()),down=int((delta[:,i]<0).sum())))
    return out
def run(name,seeds):
    test()
    data=read(file('subset'));plan=forecast(data)
    ys=read(file('y'))
    assert len(data)==47 and sum(v['arity']==2 for v in data.values())==8
    results=[]
    for m in ['1','7']:
        results+=evaluate(m,268,'base',data,ys,plan)
        for seed in seeds:
            for w in METHODS:results+=evaluate(m,seed,w,data,ys,plan)
    for lab,rows in [('raw',results),('summary',summary(results)),('contrasts',contrasts(results))]:
        save(HOME/f'bf273_{name}_{lab}.csv',rows)
if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:run(sys.argv[1],list(map(int,sys.argv[2:]))if sys.argv[2:]else list(SEEDS))
