"""Validate generation receipt, retokenize each request and response, execute, then lock policies."""
from board461 import *
from generate461 import config,tag,library,sources,workloads
from panelverify import tokenizer,verify_model
from exercisecheck import records
from schoolscore import execute
import itertools,os
def choices(g):
    shared=[(j,)*3 for j in range(3)]
    diff=list(itertools.permutations(range(3)))
    return dict(shared=shared,split=diff)
def rule(fp):
    return max((j for j,x in enumerate(fp)if x),key=lambda j:fp.count(fp[j]),default=-1)
def enumerated(v,k,domain):
    return ''.join([str(v),str(k),'_',domain])
def frozen(stage):
    return OUT/stage/'seal.json'
def sources_lock():
    return {'source':{p.name:sha(p)for p in sources()+[ROOT/'src'/f'{f}.py' for f in ('seal461','exercisecheck','draftcheck','schoolscore','draftexec','sql_guard','schema_load')]},
            'board':sha(MAN),'llg':library()}
def check(path,doc,tok):
    args=read(path/'args.json');a=config(args['v'],args['k'],args['design'],args['condition'],args['stage'])
    assert path.name==tag(a)+'_'+path.name.split('_')[-1] and args==vars(a)
    s=path/'complete.json'
    r=read(s)
    assert r['board']==sha(MAN) and r['job']==path.name.split('_')[-1]
    assert r['files']==library()
    assert read(path/'hashes.json')=={p.name:sha(p)for p in sources()}
    assert all(sha(path/'code'/k)==v for k,v in read(path/'hashes.json').items())
    assert doc['adapters'][a.v+str(a.k)]==r['ad']
    prior('7',a.v,a.k)
    verify_model(tok,'7',path,a.k)
    counts={};body={};totals=collections.Counter()
    for key,req,rng in workloads(a,doc):
        f=path/(key+'.jsonl')
        route=r['routes'][key]
        assert sha(f)==route['output']
        stats=route['cost']
        reg=records(tok,f,req,stats,batch=a.batch,toks=a.budget,limit=a.limit)
        per={q['uid']:q['top_masked'] for q in map(json.loads,f.open())}
        assert sum(per.values())==stats['top_masked'] and (key[0]!='O' or not sum(per.values()))
        for u,q in reg.items():
            q['top_masked']=per[u]
        body[key]=reg
        totals.update({k:val for k,val in stats.items()})
    assert set(body)==set(r['routes'])
    return a,body,dict(parent=path.name,run=sha(s),seconds=r['seconds'],peak=r['peak'],gpu=read(path/'environment.json')['gpu'],cost=dict(totals))
def seal(stage,paths):
    assert stage in ('grid','independent')
    dest=frozen(stage);dest.parent.mkdir(exist_ok=True,parents=True)
    assert not dest.exists()
    tok=tokenizer('7');doc=load();inputs=sources_lock()
    receipts=[];codes={};ids=doc['ids'];v=public()
    assert len(ids)==256 and set(ids)<=set(v['dev'])
    for path in paths:
        a,body,r=check(path,doc,tok)
        assert a.stage==stage
        receipts.append(r)
        for key,z in body.items():
            c=enumerated(a.v,a.k,key)
            assert c not in codes and set(z)==set(ids)
            codes[c]=z
        print('verified',r['parent'],r['cost']['n'],flush=True)
    expected={enumerated(v,k,m+g+str(j)+str(i)) for v,k,m,g,j,i in itertools.product('DM',SEEDS,GRIDS,CONDITIONS,range(3),range(3))}
    assert set(codes)==expected
    g=dest.parent/'generated.json'
    result=write(g,codes)
    queries={key:{u:q['sql'] for u,q in z.items()} for key,z in codes.items()}
    data,spent=execute(dict(v,dev=ids),queries)
    print('executed',spent,len(data),len(codes),flush=True)
    public_key=write(dest.parent/'execution.json',data)
    locks={};n=0
    for model,k,m,g in itertools.product('DM',SEEDS,GRIDS,CONDITIONS):
        for key,x in choices(g).items():
            for row in x:
                keys=[enumerated(model,k,m+g+str(j)+str(col))for col,j in enumerate(row)]
                ballot=[rule([data[u][f][1][0] if data[u][f][1] is not None else None for f in keys])for u in ids]
                locks[' '.join(keys)]=ballot
                n+=len(ids)
    assert len(locks)==2*3*2*3*9
    print('locked',n,write(dest,dict(inputs=inputs,policy=write(dest.parent/'policies.json',locks),receipts=receipts,generated=result,execution=public_key,spent=spent)))
def verify(stage):
    dst=frozen(stage)
    item=read(dst)
    assert item['inputs']==sources_lock()
    for k,f in [('generated','generated'),('execution','execution'),('policy','policies')]:
        assert item[k]==sha(dst.parent/(f+'.json'))
    for r in item['receipts']:assert sha(ROOT/'runs'/r['parent']/'complete.json')==r['run']
    return item
if __name__=='__main__':
    paths=[]
    for job in sys.argv[2:]:
        [p]=(ROOT/'runs').glob('panel461_*_'+job+'/complete.json')
        paths.append(p.parent)
    seal(sys.argv[1],paths)
