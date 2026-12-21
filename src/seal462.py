"""Public replay and execution. No evaluation labels opened."""
from generate462 import ROOT,OUT,DOC,load,read,sha,prior,SEEDS,args,tag,sources,reuse,jobs
from grade461 import layout,unpack,vcalc,validate
from seal461 import enumerated
from panelverify import tokenizer,verify_model
from exercisecheck import records
from draftexec import bounded,connect,stored_objects,fixed,solve,selftest
from fetch462 import BASE,write
from pathlib import Path
import sys,os,collections,itertools
LOCK=OUT/'seal.json'
def files():
    paths=sources()+[DOC,Path(__file__),OUT/'download.json']+[ROOT/'src'/(x+'.py')for x in
        ('seal461','grade461','exercisecheck','draftcheck','draftexec','sql_guard','schema_load','fetch462')]
    return {p.name:sha(p)for p in paths}
def audit(d,doc,tok):
    raw=read(d/'args.json');a=args(*(raw[k]for k in ('v','k','stage','part','n')));r=read(d/'complete.json')
    assert raw==vars(a)
    assert d.name==tag(a)+'_'+r['job']
    assert r['board']==sha(DOC)
    assert r['ad']==doc['adapters'][a.v+str(a.k)]
    p,z=prior('7',a.v,a.k)
    assert r['ad']==dict(folder=p.name,receipt=sha(p/'complete.json'),adapter=z['adapter'])
    assert read(d/'hashes.json')=={p.name:sha(p)for p in sources()}
    assert all(sha(d/'code'/k)==v for k,v in read(d/'hashes.json').items())
    verify_model(tok,'7',d,a.k)
    reg={};cost=collections.Counter()
    for key,rows,streams in jobs(a,doc):
        path=d/(key+'.jsonl')
        route=r['routes'][key]
        assert sha(path)==route['output']
        res=route['cost']
        assert res['top_masked']==0
        reg[key]=records(tok,path,rows,res,batch=a.batch,toks=a.budget,limit=a.limit)
        for val in reg[key].values():val['top_masked']=0
        cost.update(res)
    assert set(reg)==set(r['routes'])
    return a,reg,dict(parent=d.name,run=sha(d/'complete.json'),seconds=r['seconds'],peak=r['peak'],gpu=read(d/'environment.json')['gpu'],cost=cost)
def run_db(db):
    p=BASE/'db'/(db+'.sqlite')
    assert sha(p)==read(OUT/'download.json')['results'][p.name]
    return bounded(connect(p))
def execute(doc,codes):
    selftest()
    by=collections.defaultdict(list);result={};n=0
    for u in doc['ids']:by[doc['rows'][u]['db']].append(u)
    for db,ids in by.items():
        c=run_db(db);aux=fixed(c)
        for u in ids:
            q={k:rows[u]['sql']for k,rows in codes.items()}
            cache={s:solve(c,s) for s in dict.fromkeys(q.values())}
            result[u]={k:cache[s]for k,s in q.items()}
            n+=sum(s is not None for s in cache)
        c.close();aux.close();stored_objects.cache_clear()
        print('executed',db,len(ids),n,flush=True)
    return result,n
def seal(stage,jobids):
    assert stage in ('profile','grid')
    paths=[]
    for job in jobids:
        [p]=(ROOT/'runs').glob('bird462_*_'+job+'/complete.json')
        paths.append(p.parent)
    tok=tokenizer('7');doc=load();ids=doc['ids']
    receipts=[];codes=collections.defaultdict(dict)
    for path in paths:
        a,z,r=audit(path,doc,tok)
        assert a.stage==stage
        receipts.append(r)
        for key,t in z.items():
            k=enumerated(a.v,a.k,key)
            assert set(codes[k]).isdisjoint(t)
            codes[k].update(t)
        print('verified',r['parent'],r['seconds'],r['cost'],flush=True)
    if stage=='profile':
        print('profile',write(OUT/('profile_'+os.environ['SLURM_JOB_ID']+'.json'),dict(sources=files(),receipts=receipts)))
        return
    assert len(codes)==2*len(SEEDS)*14
    assert all(set(q)==set(ids)for q in codes.values())and not LOCK.exists()
    execs,n=execute(doc,codes)
    for v,k,g,j,c in itertools.product('DM',SEEDS,'NR',range(3),range(3)):
        code=enumerated(v,k,'O'+g+str(j)+str(c));src=enumerated(v,k,reuse(g,j,c))
        if code!=src:
            assert code not in codes
            codes[code]=codes[src]
            for u in ids:execs[u][code]=execs[u][src]
    keys=sorted(codes);idx={k:i for i,k in enumerate(keys)}
    X=unpack(ids,keys,execs,codes)
    assert len(keys)==2*len(SEEDS)*19
    locks={}
    for g in 'NR':
        arms=layout('O',g)
        for (k,l),by in arms.items():
            if k!=l:continue
            for z in by.values():
                for rows in z.values():
                    for row in rows:
                        key=' '.join(row)
                        assert key not in locks
                        locks[key]=vcalc(X['fp'][[idx[x]for x in row]]).tolist()
        validate(arms,idx,X['fp'],locks)
    assert len(locks)==2*2*len(SEEDS)*9
    print('done',write(LOCK,dict(inputs=files(),receipts=receipts,spent=n,
       data={s:write(OUT/(s+'.json'),x)for s,x in [('generated',codes),('execution',execs),('policies',locks)]})))
def verify():
    z=read(LOCK)
    assert z['inputs']==files()
    assert z['data']=={k:sha(OUT/(k+'.json'))for k in ('execution','generated','policies')}
    for r in z['receipts']:assert sha(ROOT/'runs'/r['parent']/'complete.json')==r['run']
    return z
if __name__=='__main__':
    os.umask(0o077)
    seal(sys.argv[1],sys.argv[2:])
