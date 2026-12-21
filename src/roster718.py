"""Assemble probe panels from public requests and retained demonstrations only."""
import sqlite3,os,sys,time,json,collections,functools,itertools
import call690 as chat
import invoke711 as ste
from call690 import ROOT,Path,hx,put,sha,load,gen,t,panel
OUT=ROOT/'results/program/718'
DOC=ROOT/'notes/718_pre.md'
VERS=('full','none','past','cohort','matched','single','example')
def spec(ds,o):
    if ds=='ste':
        assert o=='0';return ste,4,800
    assert ds=='sgd'and o in list('12345')
    return chat,8,520
def views(n):
    return [str(i)for i in range(n-1)]+list(VERS)
def at(n,i):
    assert 0<=i<n
    return 'full'if i+1==n else str(i)
def reference(m,ds,o,v):
    trainer,n,total=spec(ds,o)
    a=trainer.config(m,o,v)
    p=trainer.dest(a)/'checked.json';z=load(p)
    job=z['job'];folder,pin=trainer.origin(a,job)
    assert z['digest']==sha(folder/'sealed.json')and pin['adapters'][-1]
    assert pin['bills'][-1]['ask']['n']==total
    return dict(check=sha(p),job=job,sha=pin['adapters'][-1],root=z['digest'],
                inputs=pin['bills'][-1]['ask']['data']),trainer.path(folder,n-1),a
def pins(m,ds,o):
    trainer,n,total=spec(ds,o)
    a=trainer.config(m,o,'A')
    sig=trainer.pins(a)
    for p in (DOC,Path(__file__),Path(chat.__file__),Path(chat.src.__file__),Path(ste.__file__),Path(ste.src.__file__)):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
@functools.lru_cache(None)
def source(ds,o):
    trainer,n,total=spec(ds,o)
    x=trainer.src
    if ds=='ste':
        catalogs=[x.state(i)[0]for i in range(n)]
        changes=[x.get('menu',i)for i in range(n)]
        mem=x.state(n-1)[3]
        assert len(mem)==120
        questions=sum([x.get('public',i)for i in range(n)],[])
    else:
        catalogs=[x.state(o,i)[0]for i in range(n)]
        changes=[sorted({x.declare(u)for u in x.released(s,'schema')})for s in x.seq(o)]
        mem=x.state(o,n-1)[3]
        assert len(mem)==96
        questions=sum([x.released(s,'public')for s in x.seq(o)],[])
    for i,roster in enumerate(catalogs):
        prev=catalogs[i-1]if i else []
        assert roster==sorted(set(roster))==sorted(set(prev+changes[i]))
        assert set(prev)<set(roster)
    assert len(questions)==len({z['key']for z in questions})==total
    assert not {q['key']for q in questions}&{r['key']for r in mem}
    assert len(mem)==len({r['key']for r in mem})
    return catalogs,changes,mem,questions
def names(ds,menu):
    return set(menu)if ds=='ste'else {v.split('(')[0]for v in menu}
def near(ds,q,mem):
    if ds=='ste':
        assert set(q)=={'q','key'}
        assert all(ste.src.normal(q['q'])!=ste.src.normal(r['q'])for r in mem)
        return ste.src.split.rank(q,mem)[0]
    assert set(q)=={'key','dialogue','turn','text','first'}
    return chat.src.rank(q,mem)[0]
def method(ds,item):
    return item['action'if ds=='ste'else'method']
def encode(ds,q,menu,demonstrations):
    if ds=='ste':return ste.src.message(q['q'],menu,demonstrations)
    return chat.src.message(q,menu,demonstrations)
def variants(ds,o,q,choice):
    menus,blocks,_,_=source(ds,o)
    n=len(menus)
    idx=choice['at'];cohort=blocks[idx];past=menus[idx];live=menus[-1]
    target=method(ds,choice)
    only=[v for v in cohort if target in names(ds,[v])]
    assert only and set(only)<=set(cohort)<=set(past)
    opts=sorted(set(live)-set(cohort),key=lambda s:hx([81718,ds,o,q['key'],s]))
    match=sorted(cohort+opts[:len(past)-len(cohort)])
    assert len(match)==len(past)and set(cohort)<=set(match)<=set(live)
    if idx in (0,n-1):assert match==past
    forms={at(n,i):roster for i,roster in enumerate(menus)}
    forms.update(dict(none=[],past=past,cohort=cohort,matched=match,single=only,example=live))
    assert set(forms)==set(views(n))
    return forms
def material(ds,o):
    trainer,n,total=spec(ds,o)
    menus,blocks,mem,qs=source(ds,o)
    prompts={};links={};seen=collections.Counter()
    for q in qs:
        k=q['key']
        r=near(ds,q,mem)
        forms=variants(ds,o,q,r)
        u={}
        for v,shown in forms.items():
            msg=encode(ds,q,shown,[r]if v=='example'else[])
            code=hx(msg);u[v]=code
            assert prompts.setdefault(code,msg)==msg
        assert u['past']==u[at(n,r['at'])]
        seen[r['at']]+=1
        links[k]=dict(tags=u,neighbor=r['key'],age=r['at'],size=len(forms['past']),same=(forms['matched']==forms['past']),
                  cohort=len(forms['cohort']),one=len(forms['single']))
    digest={v:hx({link['tags'][v]:prompts[link['tags'][v]]for link in links.values()})for v in ('full','none')}
    assert set(seen)<=set(range(n))
    return prompts,links,dict(prompts=hx(prompts),links=hx(links),distinct=len(prompts),questions=total,
         positions=total*len(views(n)),history=hx(mem),catalogs=hx(menus),sources=hx(blocks),
         histogram=[seen[j]for j in range(n)],reference=digest,same=sum(x['same']for x in links.values()))
def proof(m,ds,o):
    sig=pins(m,ds,o);prompts,links,fee=material(ds,o)
    refs={}
    for v in 'AMN':
        ref,p,a=reference(m,ds,o,v);refs[v]=ref
        assert fee['reference']['none'if v=='N'else'full']==ref['inputs']
    tr=panel.FixedSize(t.tokenizer(m))
    widths={k:len(gen.prepare(tr,q))for k,q in prompts.items()}
    assert max(widths.values())+a.cap<=3950
    costs={v:sum(widths[x['tags'][v]]for x in links.values())for v in views(spec(ds,o)[1])}
    tr.check()
    assert pins(m,ds,o)==sig
    print('bound',m,ds,o,fee['distinct'],fee['same'],fee['histogram'],max(widths.values()),flush=True)
    return dict(pins=sig,material=fee,width=hx(widths),reference=refs,tokens=costs,n=sum(widths.values()),peak=max(widths.values()))
def loc(m,ds,o):return OUT/m/(ds+o+'.json')
def run(m,ds,orders):
    for o in orders:
        doc=proof(m,ds,o)
        print('verified',put(loc(m,ds,o),dict(job=os.environ['SLURM_JOB_ID'],**doc)),flush=True)
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])
