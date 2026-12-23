"""Reconstruct the prospective development forecasts and future teaching archives."""
import sqlite3,json,sys,itertools,collections
from pathlib import Path
import numpy as np
from trace499 import sha,hx,put
import stream1166 as st
import compare1154 as cp

VIEWS=('none','cue')
ARMS=('memory','visible','mix','hide','show')

def load():
    games,design=st.design()
    assert design==cp.load(st.LOCK)
    keys=design['starts']
    states=None
    lookup={};runs={};info={};adapters={};labels={};devices=set()
    for check in sorted(st.OUT.glob('*/checked.json')):
        x=cp.load(check)
        d=check.parent;j=d.name
        assert x['job']==j and x['receipt']==sha(d/'complete.json')
        complete=cp.load(d/'complete.json')
        assert {k:x[k]for k in complete}==complete
        assert all(sha(d/k)==v for k,v in x['digests'].items())
        m,parent,mode,view,n=x['args'];arm=x['pins']['arm1166']
        assert mode=='free' and n=='120' and view in VIEWS and st.PARENTS[m][arm]==parent
        assert x['pins']['lock1166']==sha(st.LOCK)
        src=st.s.OUT/parent
        assert x['pins']['parent1166']==sha(src/'checked.json')
        receipt=cp.load(src/'checked.json')
        label=receipt['training']['labels']
        assert labels.setdefault(m,label)==label
        assert x['source']['adapter']==receipt['digests']['adapter.safetensors']==sha(src/'adapter.safetensors')
        assert x['source']['env']==receipt['digests']['environment.json']==sha(src/'environment.json')
        assert adapters.setdefault((m,arm),x['source']['adapter'])==x['source']['adapter']
        setup=cp.load(d/'environment.json');ref=cp.load(src/'environment.json')
        for field in ('device','model','base','seed','rank','template','stop','scale'):
            assert setup[field]==ref[field]
        devices.add(setup['device'])
        rows=cp.read(d/'trace.jsonl')
        assert [r['key']for r in rows]==keys and st.s.metrics(rows)==x['metrics']
        begins=[r['steps'][0]['before']for r in rows]
        if states is None:states=begins
        assert states==begins
        assert [st.h.parts(g)[:2] for g in games]==[(z['family'],z['room'])for z in rows]
        assert (m,arm,view)not in lookup
        lookup[m,arm,view]=j;runs[j]=rows
        info[j]=dict(model=m,arm=arm,support=view,verifier=x['verifier'],parent=parent,check=sha(check),metrics=x['metrics'],
            archive=dict(successes=sum(z['win']for z in rows),
                         commands=sum(len(z['steps'])for z in rows if z['win']),
                         legal=sum(t['legal']for z in rows if z['win']for t in z['steps'])))
    assert set(lookup)==set(itertools.product(st.PARENTS,ARMS,VIEWS)),len(lookup)
    assert len(devices)==1 and 'H100' in next(iter(devices))
    return design,lookup,runs,info

def analyze():
    design,lookup,runs,info=load()
    first=next(iter(runs.values()))
    rooms=sorted({r['room']for r in first})
    assert len(rooms)==design['current']['rooms']
    weights=np.random.default_rng(1166).multinomial(len(rooms),[1/len(rooms)]*len(rooms),10000)[:,[rooms.index(r['room'])for r in first]]
    weights=weights/weights.sum(1,keepdims=True)
    def effect(x):
        reps=weights@x
        return np.round(np.stack((x.mean(0),*np.percentile(reps,[2.5,97.5],axis=0)),axis=-1),3).tolist()
    def overlap(a,b):
        joint=[(u,v)for u,v in zip(a,b,strict=True)if u['win']and v['win']]
        actions=lambda z:[t['cmd']for t in z['steps']]
        return dict(both=len(joint),same=sum(actions(u)==actions(v)for u,v in joint),
                    common_commands=[sum(len(actions(t[i]))for t in joint)for i in (0,1)])
    out=dict(plan=sha(st.PLAN),lock=sha(st.LOCK),analysis=sha(Path(__file__)),paired=sha(Path(cp.__file__)),
             current=design['current'],runs=info,comparisons={},overlap={},fields=['unaided','assisted','average','attenuation'])
    effects={}
    for m in st.PARENTS:
        def data(arm,v):return runs[lookup[m,arm,v]]
        results={};logs={}
        for a in ARMS:
            print(m,a,[(lookup[m,a,v],info[lookup[m,a,v]]['archive']['successes'],round(info[lookup[m,a,v]]['metrics']['cost'],2))for v in VIEWS])
            logs[a+'_switch']=overlap(*[data(a,v)for v in VIEWS])
        for a,b in itertools.combinations(ARMS,2):
            for v in VIEWS:
                logs[a+'_'+b+'_'+v]=overlap(data(a,v),data(b,v))
        for a,b in [('hide','mix'),('hide','show'),('memory','visible'),('hide','memory'),('hide','visible')]:
            key=a+'_minus_'+b
            off,on=[np.array([cp.win(x)-cp.win(y)for x,y in zip(data(a,v),data(b,v),strict=True)])*100. for v in VIEWS]
            edges=np.stack((off,on,(off+on)/2,off-on),axis=1)
            effects[m,key]=edges
            paired={v:cp.analyze(data(b,v),data(a,v),seed=1166)for v in VIEWS}
            matrix=effect(edges)
            assert all(matrix[i]==paired[v]['pp']for i,v in enumerate(VIEWS))
            results[key]=dict(pp=matrix,paired=paired)
            print(m,key,matrix)
        out['comparisons'][m]=results
        out['overlap'][m]=logs
    om=effects['o37','hide_minus_mix'].mean(0)
    os=effects['o37','hide_minus_show'];ps=effects['phi14','hide_minus_show']
    out['olmo_minus_phi_spread']=effect(os-ps)
    out['forecast']=dict(olmo_unaided_at_least_five=bool(om[0]>=5),olmo_positive_average=bool(om[2]>0),
        positive_spread_both=bool(min(os[:,0].mean(),ps[:,0].mean())>0),
        attenuates_both=bool(all(abs(z[:,1].mean())<abs(z[:,0].mean())for z in (os,ps))),
        larger_on_olmo=bool(os[:,0].mean()>ps[:,0].mean()))
    print('forecast',out['forecast'],out['olmo_minus_phi_spread'])
    return out

if __name__=='__main__':
    x=analyze()
    if sys.argv[1:]==['--save']:put(st.OUT/'paired.json',x)
