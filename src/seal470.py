"""Regenerate each update plan and firing condition. Seal decisions before joining outcomes."""
from clone470 import ROOT,read,write,sha,load,DOC,SEEDS,TYPES,WRITES,params,prior,name,files,check,item,schedule,queries,extras,operation
from board470 import OUT,construct
from schoolscore import execute
from exercisecheck import records,verify_model
from refresh import public
from panelverify import tokenizer
from seal461 import rule
import sys,itertools,os,collections,json
def sources():
    return {p.name:sha(p)for p in files()+[ROOT/'src'/(n+'.py')for n in ('seal470','seal461','exercisecheck','panelverify','schoolscore','draftexec','sql_guard','schema_load')]}
def inspect(tok,doc,k,j,job):
    run=ROOT/'runs'/(f'clone470_{k}_{j}_'+job)
    args=read(run/'args.json')
    a=params(k,args['prior'],j)
    assert vars(a)==args and run.name==name(a)+'_'+job
    verify_model(tok,'7',run,k)
    p,r=prior(k,a.prior,doc)
    assert sha(p/'complete.json')and len(a.labels)==4
    rec=read(run/'complete.json')
    assert (rec['job'],rec['inputs'],rec['prior'],rec['adapter'])==(job,sha(DOC),sha(p/'complete.json'),r['adapter'])
    pins=read(run/'hashes.json')
    assert pins=={q.name:sha(q) for q in files()}and all(sha(run/'code'/q)==v for q,v in pins.items())
    assert set(rec['results'])=={b+'_'+f for b,f in itertools.product(a.labels,WRITES)}
    result={};train={};models=[]
    for b,f in itertools.product(a.labels,WRITES):
        key=b+'_'+f;here=run/key;z=rec['results'][key]
        assert sha(DOC)==rec['inputs']
        if f=='N':
            assert z['adapter']==r['adapter']and 'update'not in z
            train[key]=dict(inp=0,out=0,padded=0)
        else:
            assert sha(here/'adapter.safetensors')==z['adapter']!=r['adapter']
            models.append(z['adapter'])
            assert sha(here/'train.json')==z['update']
            t=read(here/'train.json')
            ids,steps=schedule(a,doc,b,f)
            assert ids==t['ids']and steps==t['steps']
            check(steps,t['trace'],ids,doc,a.peak)
            train[key]={s:sum(x[v]for x in t['trace'])for s,v in zip(('inp','out','padded'),('input','output','padded'))}
        panel=doc['bundles'][b]
        def verify(v,items):
            path=here/(v+'.jsonl')
            assert sha(path)==z['routes'][v]['output']
            return records(tok,path,items,z['routes'][v]['cost'],a.batch,a.budget,a.limit)
        public=[verify(str(l),queries(a,b,panel,l)[0])for l in range(3)]
        req,_,links=extras(a,b,panel,{u:q['sql']for u,q in public[0].items()})
        assert links==z['links']and set(z['routes'])==set(['0','1','2']+(['review']if req else []))
        review=verify('review',req)if req else {}
        for m in WRITES:
            gen={}
            for u in panel['ids']:
                addr=item(m,u);q={str(i):x[addr] for i,x in enumerate(public)}
                for v in WRITES:
                    if v+'|'+addr in links:q[v]=review[links[v+'|'+addr]]
                gen[u]=q
            result[b,f,m]=gen
    assert len(set(models))==8
    print('checked',run.name,flush=True)
    return result,dict(run=run.name,seal=sha(run/'complete.json'),warm=a.prior,train=train,models=models)
def decide(row,rule_doc,active,selection=True):
    fp=[x['den'][0] if x['den']else None for x in row]
    if active and selection:
        restricted=[z if rule_doc['op']in operation(x['sql'])else None for x,z in zip(row,fp)]
        if any(restricted):fp=restricted
    return rule(fp)
def policy(task,gen,v):
    # All three procedures see the identical first draft. The selector uses a check only on a trigger.
    rule_doc=task['fired'][v]
    change=bool(rule_doc and rule_doc['op']not in operation(gen['0']['sql']))
    assert change==(v in gen)
    first,second,third=(gen[str(j)]for j in range(3))
    reply=gen[v]if change else third
    base=[first,second,third];prompt=[first,second,reply]
    a=decide(prompt,rule_doc,change)
    d=decide(base,rule_doc,False)
    b=decide(prompt,rule_doc,change,False)
    c=decide(base,rule_doc,change)
    if not change:assert a==d==b==c
    return [change,a,b,c,d]
def sealjobs(jobs):
    assert len(set(jobs))==len(jobs)==6
    tok=tokenizer('7')
    doc=load()
    assert construct()==doc
    allgen={};proofs=[]
    for (k,j),job in zip(itertools.product(SEEDS,range(3)),jobs):
        out,proof=inspect(tok,doc,k,j,job)
        allgen.update({(k,*key):v for key,v in out.items()})
        proofs.append(proof)
    assert len(set(q['warm']for q in proofs))==2 and len({z for q in proofs for z in q['models']})==48
    assert len(allgen)==2*12*9
    byu=collections.defaultdict(dict)
    for cases in allgen.values():
        for u,g in cases.items():
            for val in g.values():byu[u][val['sql']]=None
    context=public();ids=[u for u in context['dev'] if u in byu]
    assert len(ids)==len(byu)
    regs={u:list(z)for u,z in byu.items()}
    queries0={j:{u:regs[u][j]if j<len(regs[u])else None for u in ids}for j in range(max(map(len,regs.values())))}
    cache,num=execute(dict(context,dev=ids),queries0)
    for u in ids:
        for j,t in enumerate(regs[u]):byu[u][t]=cache[u][j]
    rows=[];counts=collections.Counter()
    for (k,b,f,m),cases in sorted(allgen.items()):
        p=doc['bundles'][b]
        assert list(cases)==p['ids']
        for u,g in cases.items():
            for val in g.values():
                status,den=byu[u][val['sql']]
                val.update(den=den,status=status[0])
                assert bool(den)==(status[0]=='ok')
                counts[status[0]]+=1
            task=p['tasks'][u]
            choices={v:policy(task,g,v)for v in WRITES}
            assert all(p[-1]==choices['N'][1]for p in choices.values())
            rows.append(dict(k=k,b=b,w=f,m=m,u=u,gen=g,choices=choices))
    assert len(rows)==8640
    out=dict(rows=rows,sources=sources(),models=proofs,unique_sql=num,counts=counts)
    print('sealed',OUT,num,counts,write(OUT/'seal.json',out))
def unit():
    row=[dict(den=[v],sql=code)for v,code in [('1','select a'),('1','select b'),('2','select count(*)')]]
    assert decide(row,{'op':'count'},True)==2
    assert decide(row,{'op':'count'},True,False)==0
    row[-1]['den']=None
    assert decide(row,{'op':'count'},True)==0
    assert decide(row[2:],None,False)==-1
    z=load();assert z==construct()
    for k,j in itertools.product(SEEDS,range(3)):
        a=params(k,'0',j)
        for b in a.labels:
            p=z['bundles'][b]
            for v in 'FR':schedule(a,z,b,v)
            req,streams=queries(a,b,p,2)
            r,s,l=extras(a,b,p,{i:None for i,q in req})
            for i,q in r:assert streams[i[2:]]==s[i]
    print('placement fixtures passed')
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='unit':unit()
    else:sealjobs(sys.argv[1:])
