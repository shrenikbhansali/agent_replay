"""Post-acquisition replay diagnostics. No dependence on an evaluation request or game."""
import sqlite3,sys,os,time,itertools,functools,collections
import arrive628 as decide
from arrive628 import ROOT,Path,hx,sha,put,load,gen,cold,t,panel,data,lib,cur
OUT=ROOT/'results/program/637'
DOC=ROOT/'notes/637_pre.md'
K=(8,32)
CODES='E0LU'
def conf(m,b):
    a=cold.config(m,'C')
    assert b.isdigit();a.base=b
    return a
def pins(a):
    sig=cold.pins(a)
    for p in (Path(__file__),DOC,Path(decide.__file__),Path(decide.grammar.__file__),Path(gen.__file__)):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def folder(a,j):return ROOT/'runs'/('_'.join(['diag637',a.m,a.base,j]))
def dest(a):return OUT/a.m/a.base
@functools.lru_cache(None)
def examples(k):
    assert k in K
    parts=decide.earlier()
    earlier=lib.learn(parts[0]);history=decide.stream(k)
    bank=lib.learn(parts[0]+history)
    assert len(earlier)==4 and len(bank)==6 and set(earlier)<set(bank)
    old=[r for b in parts for z in b if(r:=cold.unit(z,earlier))][-96:]
    late=[r for z in history if(r:=cold.unit(z,bank))]
    membership={z['case']:'AB'[i%2]for i,z in enumerate(history)}
    group={r['key']:membership.get(r['key'],'E')for r in old+late}
    assert len(old)==96 and len(group)==len(old)+len(late)
    assert len(late)==16 if k==8 else len(late)>=48
    pool=(old+late)[-96:]
    return old,late,pool,earlier,bank,group
def context(x,pool,c):
    if c in '0E':return []
    norm=data.lessons.norm
    ok=[u for u in pool if u['key']!=x['key']and norm(u['q'])!=norm(x['q'])]
    near=decide.rank(x,ok,c)
    assert len(near)==3 and all(z['key']!=x['key']and norm(x['q'])!=norm(z['q'])for z in near)
    return near
@functools.lru_cache(None)
def release(k):
    old,late,pool,early,bank,groups=examples(k)
    registry={};demos={};maps={}
    for c in CODES:
        active=early if c=='E'else bank
        entries=old if c=='E'else old+late
        for x in entries:
            assert lib.emit(lib.decode(x['call'],active))==x['call']
            near=context(x,pool,c)
            text=cold.message(x,active,near)
            j=x['key']
            maps.setdefault(c,{})[j]=hx(text)
            assert registry.setdefault(hx(text),text)==text
            demos.setdefault(c,{})[j]=[r['key']for r in near]
    return registry,maps,demos,dict(prefix=hx(groups),history=hx([old,late]),bank=hx(bank),early=hx(early),pool=hx(pool),
                                      examples=hx(demos),positions=hx(maps),prompts=hx(registry))
def assignments():
    labels={};books={};versions={}
    for k in K:
        old,late,pool,early,bank,groups=examples(k)
        prompts,maps,demos,versions[str(k)]=release(k)
        for c,idx in maps.items():
            basis=early if c=='E'else bank
            sig=hx(sorted(basis))
            book=books.setdefault(sig,basis)
            assert all(book[n]['steps']==basis[n]['steps']for n in book)
            for key,j in idx.items():
                assert labels.setdefault(sig,{}).setdefault(j,prompts[j])==prompts[j]
    assert len(labels)==len(books)==2
    return labels,books,versions
def source(a):
    d,r,key=cold.approved(cold.config(a.m,'C'),a.base);path=cold.path(d,6)
    assert sha(path)==r[6]['weights']
    return path,dict(check=key,file=r[6]['weights'])
def sealed(a,j):
    d=folder(a,j);z=load(d/'sealed.json')
    assert z['job']==j and z['pins']==pins(a)and load(d/'args.json')==vars(a)
    assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')and z['raw']==sha(d/'records.json')
    assert z['source']==source(a)[1]
    e=load(d/'environment.json')
    assert e['seed']==a.seed and e['model']==load(ROOT/'env'/(a.m+'.json'))and e['rank']==a.rank and e['target']=='full'
    return d,z
def locked(a):
    where=dest(a);cert=where/'checked.json';z=load(cert);d,meta=sealed(a,z['job'])
    p=where/'answers.json'
    assert sha(p)==z['digest']and z['seal']==sha(d/'sealed.json')and z['versions']==meta['versions']
    assert z['versions']==assignments()[2]
    return load(p),sha(cert)
def details(lines,k):
    old,late,pool,early,bank,groups=examples(k)
    prompts,idx,demos,proof=release(k)
    outcomes={}
    report={}
    for row in old+late:
        j=row['key'];grp=groups[j]
        truth=lib.decode(row['call'],bank)
        cells={}
        for c in CODES:
            if c=='E'and grp!='E':continue
            pred=lines[idx[c][j]];result=lib.decode(pred['call'],bank)
            assert result and lib.emit(result)==pred['call']and pred['id']==idx[c][j]
            cells[c]=dict(error=int(result!=truth),routine=int(result['code']!=truth['code']),
                          obj=int(result['obj']!=truth['obj']),place=int(result['place']!=truth['place']))
        outcomes[j]=cells
        marker=report.setdefault(grp,collections.Counter())
        marker.update(n=1,change=int(cells['0']['error']!=cells['L']['error']),
            helped=int(cells['0']['error']>cells['L']['error']),hurt=int(cells['0']['error']<cells['L']['error']))
        marker.update({c:r['error']for c,r in cells.items()})
    return outcomes,report
def run(mode,*args):
    start=time.monotonic();job=os.environ['SLURM_JOB_ID'];assert mode in ('ask','verify','test')
    if mode=='verify':j,*args=args
    else:j=job
    a=conf(*args);sig=pins(a);where=dest(a)
    learner,base=source(a);msgs,books,versions=assignments()
    print('items',[(len(books[k]),len(q))for k,q in msgs.items()],flush=True)
    if mode=='test':
        print('source',put(where/'audit.json',dict(pins=sig,source=base,versions=versions,job=job)));return
    audit=load(where/'audit.json')
    assert audit['pins']==sig and audit['source']==base and audit['versions']==versions
    if mode=='ask':
        import torch
        from schoollm import loadweights
        d=folder(a,j);d.mkdir(parents=True,exist_ok=False)
        archive=panel.snapshot(d,sig);put(d/'args.json',vars(a))
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok
        r.reset();loadweights(r,learner);r.net.eval()
        records={}
    else:
        d,doc=sealed(a,j);tr=panel.FixedSize(t.tokenizer(a.m));records=load(d/'records.json')
        assert doc['versions']==versions and doc['audit']==sha(where/'audit.json')
    lines={};prices={}
    for key,items in msgs.items():
        compiler=decide.Decoder(books[key])
        if mode=='ask':records[key]=compiler.greedy(r,items,cap=decide.CAP,budget=22528)
        else:
            for code,text in items.items():
                rec=records[key][code];compiler.check(tr,text,rec,decide.CAP)
                reply=gen.decoded(tr,rec)
                assert code not in lines and lib.emit(lib.decode(reply,books[key]))==reply
                lines[code]=dict(call=reply,id=code,inputs=rec['tokens'],outputs=len(rec['seq']))
        assert set(records[key])==set(items)
        batches=list(records[key].values())
        prices[key]=dict(queries=len(batches),inputs=sum(x['tokens']for x in batches),outputs=sum(len(x['seq'])for x in batches))
        print(mode,len(items),round(time.monotonic()-start,2),flush=True)
    assert sig==pins(a)and set(records)==set(msgs)
    if mode=='ask':
        print('sealed',put(d/'sealed.json',dict(job=j,pins=sig,source=base,versions=versions,charges=prices,code=archive,
                 raw=put(d/'records.json',records),audit=sha(where/'audit.json'),env=sha(d/'environment.json'),seconds=time.monotonic()-start)))
    else:
        tr.check();assert prices==doc['charges']
        reports={}
        for k in K:
            records,report=details(lines,k)
            reports[str(k)]=dict(report=report,keys=hx(records))
            print('errors',k,{g:dict(r)for g,r in report.items()},flush=True)
        print('verified',put(where/'checked.json',dict(job=j,validator=job,seal=sha(d/'sealed.json'),versions=versions,results=reports,
               digest=put(where/'answers.json',lines),seconds=time.monotonic()-start)))
        assert locked(a)[0]==lines
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
