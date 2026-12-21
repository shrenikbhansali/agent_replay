"""Score text invocations without executing them. API-cluster intervals condition on the selected fits."""
import sqlite3,os,sys,re,math,json,itertools,collections,functools
import invoke711 as train
from invoke711 import ROOT,Path,src,hx,put,sha,load
from prompt710 import call,payload,split,dump
from catalogue699 import write
import numpy as np
OUT=ROOT/'results/program/712'
METRICS=('joint','method','arguments','valid','declared','strict','eos','newest','copy','inputs','outputs')
def parse(p):
    s=p['text'].strip()
    head=re.match(r'([^\n\r{]*?[^\s{])[ \t]+(?=\{)',s)
    name=head[1]if head else ''
    if not head or not p['stopped']or p['special']:return name,None
    try:args=payload(s[head.end():])
    except (ValueError,TypeError,RecursionError,UnicodeError):return name,None
    return name,args
def check(p,g):
    op,o=parse(p)
    name=int(op==g['action']);exact=int(o is not None and dump(o)==dump(g['args']))
    ok=int(bool(op and o is not None))
    return op,dict(method=name,arguments=exact,valid=ok,joint=name*exact,eos=int(p['stopped']),strict=int(ok and p['text'].strip()==call(g)))
def test():
    x=dict(action='Unusual%%Full Name 20',args={'A':1,'B':'hi'})
    op=x['action']
    for s,eos,spec,method,valid,joint in [
            (call(x),1,0,1,1,1),(' '+op+'  { "B": "hi","A" : 1 } \n',1,0,1,1,1),
            ('Earlier '+call(x),1,0,0,1,0),(op+'{"B":"hi","A":1}',1,0,0,0,0),
            (op+' {"A":1.0,"B":"hi"}',1,0,1,1,0),(op+' {"A":true,"B":"hi"}',1,0,1,1,0),
            (op+' {"A":0,"A":1,"B":"hi"}',1,0,1,0,0),(op+' {"A":NaN}',1,0,1,0,0),
            (call(x)+' result',1,0,1,0,0),(call(x),0,0,1,0,0),(call(x),1,1,1,0,0),('x\n'+call(x),1,0,0,0,0)]:
        u,m=check(dict(text=s,stopped=eos,special=spec),x)
        assert (m['method'],m['valid'],m['joint'])==(method,valid,joint),(s,m)
    names=set()
    for i in range(4):
        if i:names.update(split.fetch('menu',i-1))
        for e in split.fetch('fit',i):
            assert e['action']not in names
            op,v=check(dict(text=call(e),stopped=True,special=False),e)
            assert v['strict']==v['joint']==1 and op==e['action']
    print('12 adversarial cases and 1200 teaching calls passed',flush=True)
def tape():
    data={}
    for i in range(4):
        for x in split.fetch('truth',i):
            assert x['key']not in data and x['action']in split.fetch('menu',i)
            data[x['key']]=dict(**x,at=i)
    return data
def collect(b,v,truth):
    a=src.config('olmo'+b,'0',v)
    lines,z,h=train.access(a)
    budget=[];rows=[]
    for i,(u,bill)in enumerate(zip(lines,z['bills'],strict=True)):
        registry,examples,block,ret=src.state(i)
        known={call(q)for q in examples}
        active={q['action']for q in block}
        earlier={q['action']for q in src.state(i-1)[3]}if i else set()
        mem={q['key']:q for q in ret}
        assert set(u['routes'])=={k for k,q in truth.items()if q['at']<=i}
        for k,feature in u['routes'].items():
            x=truth[k];p=u['proposals'][feature['prompt']]
            name,s=check(p,x);text=p['text'].strip()
            op=x['action'];target=call(x)
            assert op in registry and feature['age']==i
            rows.append(dict(model=b,policy=v,read=i,at=x['at'],key=k,api=hx(op),job=z['job'],
                 prior=int(op in earlier),repeat=int(target in known),empty=int(not x['args']),**s,declared=int(name in registry),
                 newest=int(name in active),copy=int(any(text==call(mem[r])for r in feature['demos'])),
                 inputs=p['inputs'],outputs=p['outputs']))
        budget.append(dict(model=b,job=z['job'],**bill['train'],**{'read_'+k:t for k,t in bill['ask'].items()}))
    assert len(rows)==(12+25+37+50)*16
    return rows,budget,dict(job=z['job'],receipt=h)
def panels(r):
    i=r['read'];j=r['at']
    yield 'round'+str(i+1)
    yield 'step'+str(i+1)+'_batch'+str(j+1)
    if i==j:yield 'arrival'
    if i>j:yield 'later'
    if i!=3:return
    yield 'end'
    yield 'end_repeat'if r['repeat']else'end_new'
    yield 'end_empty'if r['empty']else'end_nonempty'
    if r['repeat']==0 and r['empty']==0:yield 'end_new_nonempty'
    if j==3:
        yield 'end_last';return
    yield 'end_early'
    yield 'end_early_repeat'if r['repeat']else'end_early_new'
    yield 'end_early_kept'if r['prior']else'end_early_missing'
def estimates(b,cells,raw):
    grouping=collections.defaultdict(list)
    for r in raw:
        for p in panels(r):grouping[p].append(r)
    pairs=[q for q in ('M-A','M-N','N-A','M-S','M-P','P-S','L-T','L-M','T-A','ME-AE','ME-NE','ME-M','AE-A','NE-N','N-S')if all(v in cells for v in q.split('-'))]
    means=[];effects=[];byapi=[]
    for p,sl in sorted(grouping.items()):
        names=sorted({(r['at'],r['api'])for r in sl})
        by=collections.defaultdict(list)
        for r in sl:by[r['policy'],r['at'],r['api']].append(r)
        score={};dims={};direct={}
        for a in cells:
            sub=[r for r in sl if r['policy']==a]
            scores=[];n=[];dims[a]=set()
            for i,k in names:
                pieces=by[a,i,k];assert pieces
                n.append(len(pieces))
                dims[a].update((r['read'],r['key'])for r in pieces)
                s=np.mean([[r[m]for m in METRICS]for r in pieces],axis=0)
                scores.append(s)
                byapi.append(dict(model=b,group=p,policy=a,stage=i,api=k,n=len(pieces),**dict(zip(METRICS,s))))
            score[a]=np.asarray(scores)
            direct[a]=np.asarray(n)
            for wt,q in [('api',None),('request',n)]:
                s=np.average(scores,weights=q,axis=0)
                means.append(dict(model=b,group=p,policy=a,weight=wt,n=len(sub),apis=len(names),**dict(zip(METRICS,s))))
        assert all(v==dims[cells[0]]for v in dims.values())
        if p=='end_early':assert len(names)==37 and len(dims[cells[0]])==592
        if p=='end_new':assert len(dims[cells[0]])==159
        if p=='end_new_nonempty':assert len(dims[cells[0]])==158
        if p=='end':assert len(names)==50 and len(dims[cells[0]])==800
        if p not in ('end','arrival','end_early','end_last','end_early_new','end_new','end_new_nonempty','end_early_kept','end_early_missing','later'):continue
        rng=np.random.default_rng(50712)
        draws=np.zeros((10000,len(names)))
        for stage in sorted(set(i for i,k in names)):
            cols=[j for j,(i,k)in enumerate(names)if i==stage]
            draws[:,cols]=rng.multinomial(len(cols),[1/len(cols)]*len(cols),size=10000)
        draws/=len(names)
        for pair in pairs:
            v,u=pair.split('-')
            diff=score[v]-score[u]
            means_vec=diff.mean(axis=0)
            if p=='end_early':assert np.all(direct[v]==16)
            interval=np.quantile(draws@diff,[.025,.975],axis=0)
            for c,k in enumerate(METRICS):
                effects.append(dict(model=b,group=p,contrast=pair,n=len(dims[v]),apis=len(names),metric=k,
                    delta=means_vec[c],lo=interval[0,c],hi=interval[1,c],request=np.average(diff[:,c],weights=direct[v]),
                    up=int(sum(diff[:,c]>0)),down=int(sum(diff[:,c]<0)),tie=int(sum(diff[:,c]==0))))
    return means,effects,byapi
def run(b,*cells):
    assert cells and len(cells)==len(set(cells))
    truth=tape();meta={};raw=[];budget=[]
    for v in cells:
        rows,bills,sig=collect(b,v,truth);raw+=rows;budget+=bills;meta[v]=sig
    means,effects,byapi=estimates(b,cells,raw)
    folder=OUT/b/'_'.join(cells)
    folder.mkdir(exist_ok=False,parents=True)
    tables={k:write(folder/(k+'.csv'),v)for k,v in dict(cases=raw,budgets=budget,means=means,effects=effects,methods=byapi).items()if v}
    print('verified',put(folder/'verified.json',dict(job=os.environ['SLURM_JOB_ID'],proofs=meta,
        lock=sha(split.LOCK),code=sha(Path(__file__)),files=tables)))
if __name__=='__main__':
    os.umask(0o077);test()
    if sys.argv[1:]!=['selftest']:run(*sys.argv[1:])
