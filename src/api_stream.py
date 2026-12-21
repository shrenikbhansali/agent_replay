"""Online experiments. The only new information from the environment is one bit per submitted singleton."""
import numpy as np
from collections import defaultdict,Counter
from api_data import ROOT,OUT,fn,order,read,sha,accepted,parse,dump,equal
from api_lessons import retrieval
REGIMES=('visible','mix','pair','target','blind','pressure','rehearse','joint')
VIEWS=('plain','recall')
def stage_keys(data,t):
    assert len(data)==2764 and 0<=t<4
    return list(data)[t*691:(t+1)*691]
def withheld(u):return int(order('holdout268',u),16)%5==0
class Simulator:
    def __init__(self):
        self._targets=read(fn('train','y')); self._tried=set()
    def submit(self,u,response):
        assert u in self._targets and u not in self._tried
        self._tried.add(u)
        return accepted(response,self._targets[u])
def incorporate(simulator,stream,t,attempts,bank,checks):
    assert set(attempts)==set(stage_keys(stream,t)) and len(attempts)==691
    for k in stage_keys(stream,t):
        text=attempts[k]
        if simulator.submit(k,text):
            assert k not in bank and k not in checks
            item=dict(**stream[k],arg=parse(text),stage=t)
            (checks if withheld(k)else bank)[k]=item
def held_pairs(checks,t,n,seed):
    rng=np.random.default_rng(seed+6701+t)
    def choose(keys,count):
        assert keys
        idx=[]
        while len(idx)<count:idx.extend(rng.permutation(len(keys)).tolist())
        return [keys[k]for k in idx[:count]]
    allkeys=list(checks)
    ids=choose([k for k in allkeys if checks[k]['stage']==t],n if t==0 else n//2)
    if t:ids+=choose([k for k in allkeys if checks[k]['stage']!=t],n-n//2)
    assert len(set(v['name']for v in checks.values()))>=2
    out=[]
    for k in ids:
        while True:
            h=allkeys[rng.integers(len(allkeys))]
            if checks[h]['name']!=checks[k]['name']:break
        out.append([k,h,int(rng.integers(2))])
    return out
def join(x,z,front):
    return ' '.join([x['q'],z['q']]if front else [z['q'],x['q']])
def consultations(checks,bank,pages,schedule):
    retr=retrieval(bank)
    for v in VIEWS:
        for flag in ('page','bare'):
            reqs=[]
            for j,(k,h,front)in enumerate(schedule):
                x=checks[k];name=x['name']
                q=join(x,checks[h],front)
                reqs.append((str(j),(q,name,pages[name]if flag=='page'else None,retr(q,name)if v=='recall'else None)))
            yield v+'_'+flag,reqs
def analyze(checks,schedule,predictions):
    results=[]
    for j,(k,h,front)in enumerate(schedule):
        x=checks[k]
        outcome={v:int(accepted(table[str(j)],x['arg']))for v,table in predictions.items()}
        assert set(outcome)=={v+'_'+f for v in VIEWS for f in ('page','bare')}
        results.append(dict(uid=k,partner=h,front=front,name=x['name'],**outcome))
    return results
def counts_by_name(history):
    c=defaultdict(Counter)
    for r in history:
        g=c[r['name']];p=r['plain_page'];b=r['plain_bare']
        g['seen']+=1;g['ground']+=1-p;g['rescue']+=p*(1-b);g['bare']+=b;g['harm']+=(1-p)*b
        g['recall']+=r['recall_bare'];g['recall_page']+=r['recall_page']
    return c
def lessons(bank,pages,method,history,t,n,seed):
    rng=np.random.default_rng(seed+13*t)
    keys=list(bank)
    counts=counts_by_name(history)
    assert len(keys)>40 and len(set(x['name']for x in bank.values()))>=2
    ids=[]
    if method=='pressure':
        weights=[]
        for x in bank.values():
            st=counts[x['name']]
            weights.append((4+st['ground']+st['rescue'])/(6+st['seen']))
        ids=rng.choice(len(keys),n,p=np.array(weights)/sum(weights)).tolist()
    while len(ids)<n:ids.extend(rng.permutation(len(keys)).tolist())
    records=[];trace=[]
    for i in ids[:n]:
        k=keys[i];x=bank[k]
        while True:
            h=keys[rng.integers(len(keys))];z=bank[h]
            if z['name']!=x['name']:break
        u,w,place=rng.random(3)
        stat=counts[x['name']]
        p=.5
        if method=='visible':p=1.
        elif method=='blind':p=0.
        elif method in ('target','pressure','joint'):
            p=(2+stat['ground'])/(4+stat['rescue']+stat['ground'])
        show=bool(u<p)
        add=(method not in ('visible','mix')and w<.5)
        q=join(x,z,place<.5)if add else x['q']
        doc=pages[x['name']]if show else None
        records.append(((q,x['name'],doc),dump(x['arg'])))
        trace.append([k,h if add else '',show,int(place<.5),p])
    return records,trace
