"""Verify training, restore OLMo incumbents, and seal full-denominator decisions."""
from train475 import DOC,OUT,TRAIN,load,sha,write,read,ROOT,TASKS,LOCAL,LANG,SEEDS,tag,params,files,evaluations,corpus,check,get
from board466 import tok
from seal469 import verify as verify_local,dest
from seal466 import verify as verify_lang,path
from exercisecheck import verify_model,records
from refresh import tasks
from moresamples import prior
from pathlib import Path
import sys,itertools,os,collections
def paths():
    return {p.name:sha(p)for p in files()+[Path(__file__)]+[ROOT/'src'/(k+'.py')for k in
       ('seal469','seal466','exercisecheck','draftcheck')]}
def inspect(tr,doc,job,cache):
    [r]=(ROOT/'runs').glob('paired475_*_'+job+'/complete.json')
    d=r.parent;args=read(d/'args.json')
    a=params(args['v'],args['k']);z=read(r)
    assert args==vars(a)and d.name==tag(a)+'_'+job and z['job']==job
    verify_model(tr,'7',d,a.k)
    assert z['adapter']==sha(d/'adapter.safetensors')and z['trace']==sha(d/'train.json')and z['inputs']==sha(DOC)
    assert max(z['begin'],z['end'])<.025
    pin=read(d/'hashes.json')
    assert pin=={p.name:sha(p)for p in files()}and all(sha(d/'code'/s)==v for s,v in pin.items())
    if a.v not in cache:cache[a.v]=corpus(tr,doc,a.v)
    t=read(d/'train.json')
    check(doc,a,t['steps'],t['stats'],cache[a.v])
    out={}
    for route,items,b,tokens in evaluations():
        p=d/(route+'.jsonl');q=z['routes'][route]
        assert q['output']==sha(p)
        out[route]=records(tr,p,items,q['cost'],b,tokens,a.limit)
    print('checked',d.name,flush=True)
    return a,out,dict(run=d.name,seal=sha(r),traced=z['trace'],adapter=z['adapter'],cost=z['routes'],train=z['train'],wall=z['wall'])
def baselines(tr,seeds):
    local=verify_local('7')
    verify_lang('olmo7');p=path('olmo7')
    lang=read(p.parent/'generated.json')
    out={};proof={}
    panel=get(TASKS)
    for k,v in itertools.product(seeds,'DM'):
        actor=v+str(k);d,r=prior('7',v,k)
        dest0=d/'M.jsonl';c=r['routes']['M']
        assert sha(dest0)==c['output']
        z=records(tr,dest0,tasks('M'),c['cost'])
        out[actor]=dict(local=local[actor],language=lang[actor+'_ON00'],source={u:z[u]for u in panel['dev']})
        proof[actor]=dict(local=sha(dest('7')/'seal.json'),language=sha(p),source=sha(d/'complete.json'),adapter=r['adapter'])
    return out,proof
def assert_complete(allcases,req):
    for t,rows,b,tok_budget in req:
        assert all(set(case[t])==set(u for u,q in rows)for case in allcases.values())
        print('verified',len(allcases),t,len(rows))
def location(stage):
    assert stage in ('one','all')
    return OUT/stage
def seal(stage,jobs):
    d=location(stage);tr=tok('olmo7');doc=load()
    seeds=SEEDS[:1]if stage=='one'else SEEDS
    cases,proof=baselines(tr,seeds)
    assert len(jobs)==len(set(jobs))==len(seeds)*len(TRAIN)
    mem={};new=[]
    for job in jobs:
        a,y,t=inspect(tr,doc,job,mem);actor=a.v+str(a.k)
        assert actor not in cases
        cases[actor]=y
        new.append(t)
    assert set(cases)=={v+str(k)for v in 'DM'+TRAIN for k in seeds}
    assert_complete(cases,evaluations())
    print('sealed',write(d/'seal.json',dict(sources=paths(),proof=proof,runs=new,answers=write(d/'responses.json',cases))))
def verified(stage):
    p=location(stage);s=read(p/'seal.json')
    assert paths()==s['sources']and sha(p/'responses.json')==s['answers']
    assert all(sha(ROOT/'runs'/n['run']/'complete.json')==n['seal']for n in s['runs'])
    return read(p/'responses.json')
def unit():
    tr=tok('olmo7');doc=load()
    d,p=baselines(tr,SEEDS)
    assert_complete(d,evaluations())
    for v in TRAIN:assert len(corpus(tr,doc,v))==2271
    print('verified all new corpora and all incumbents')
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='unit':unit()
    else:seal(sys.argv[1],sys.argv[2:])
