"""Release just the two supervised source histories to the placement study."""
import sqlite3,os,sys,time,collections,math
import transfer579 as interface
from transfer579 import ROOT,Path,sha,hx,put,load,board,frame,grid,core,deploy,panel,t,json
from deploy558 import flow,c,src
DOC=ROOT/'notes/582_pre.md'
OUT=ROOT/'results/program/582'
LOCK=OUT/'closed.json'
STATES='0DC'
BUNDLES=frame.BUNDLES
def pins():
    files=[DOC,Path(__file__),Path(interface.__file__),Path(src.__file__),Path(c.__file__),
           frame.ENROLL,interface.OUT/'alignment.json',board.OUT/'T/verified.json',ROOT/'src/record531.py']
    return dict(files={str(p.resolve().relative_to(ROOT)):sha(p)for p in files},interface=board.pins())
def keys(doc,u):
    dep=frame.stream(doc,u,'source')
    target=frame.stream(doc,u,'target')
    comp=frame.stream(doc,u,'other')
    cv=frame.stream(doc,u,'conventional')
    shared=list(dict.fromkeys(t for t,i in cv if (t,i)in set(dep)))
    assert len(shared)==3
    alt=[x for x in cv if x not in set(target) and x[0]!=shared[-1]]
    test=target+comp
    assert len(alt)==len(dep)==28 and len(test)==len(set(test))==64
    assert len(set(dep)|set(alt))==48 and len(set(dep)&set(alt))==8
    assert {k[0]for k in dep+alt}.isdisjoint(k[0]for k in test)
    assert len(set(dep+alt+test))==112
    return dict(D=dep,C=alt,test=test)
def book(rows):
    use=flow.approved(rows)
    targets=flow.targets(use)
    assert use and targets and len(targets)==sum(len(g['steps'])for g in use)
    actions=c.samples('grid',use)
    assert len(actions)==len(targets)and all(item[5]in item[4]for item in actions)
    compiled=c.programs(actions,len(use))
    assert len(compiled)<=48 and all(x['support']>=6 and not x['selector'].startswith('case/')for x in compiled)
    return dict(rules=compiled,win=len(use),steps=sum(len(x['steps'])for x in rows),approved=len(actions),
                missions=len(set(x['goal']for x in rows)),positive_missions=len(set(x['goal']for x in use)))
def released(doc,pack,u,v):
    if v=='0':return [],[]
    assert v in ('D','C')
    schedule=keys(doc,u);node=pack[str(u)]
    seq=[node['public'][hx(k)]for k in schedule[v]]
    assert len(flow.index(seq))==28 
    stats=book(seq)
    assert stats==node['summary'][v]
    return flow.approved(seq),stats['rules']
def rebuild(doc,u,ref,guard,cls):
    k=keys(doc,u);source=list(dict.fromkeys(k['D']+k['C']))
    assert len(source)==48
    env=interface.Session(guard,cls,doc,True)
    bank=src.Collect(source)
    try:
        runs=core.batch(env,source,'T',[],None,None,None,bank)
        assert len(runs)==len(env.log)==len(source)
        for ident,log,g in zip(source,env.log,runs):
            assert g['case']==log['case']==hx(ident)
            raw=dict(log,commands=[p['cmd']for p in g['path']])
            assert raw==ref[g['case']]and g['score']==log['reward']and g['win']==log['win']
        public=flow.index(bank.finalize(runs))
    finally:env.close()
    assert set(public)==set(map(hx,source))and set(public).isdisjoint(map(hx,k['test']))
    info={v:book([public[hx(x)]for x in k[v]])for v in ('D','C')}
    return dict(public=public,summary=info)
def access():
    z=load(LOCK)
    assert z['pins']==pins()and z['lessons']==sha(OUT/'lessons.json')
    doc=frame.checked()
    p=load(OUT/'lessons.json')
    assert set(p)==set(map(str,BUNDLES))
    for u in BUNDLES:
        schedule=keys(doc,u)
        assert set(p[str(u)]['public'])==set(hx(x)for x in schedule['D']+schedule['C'])
    return doc,p
def run():
    start=time.monotonic()
    with interface.session():
        stamp=pins()
        assert load(interface.OUT/'alignment.json')['interface']==sha(Path(interface.__file__))
        doc=frame.checked()
        loc=board.OUT/'T'
        assert load(loc/'verified.json')['source']==sha(loc/'played.json')
        assert load(loc/'played.json')['pins']==board.pins()
        assert load(loc/'played.json')['actions']==sha(loc/'commands.json')
        ref=load(loc/'commands.json')
        pack={};total=collections.Counter()
        with grid.world()as (guard,cls):
            for u in BUNDLES:
                p=pack[str(u)]=rebuild(doc,u,ref,guard,cls)
                for v in 'DC':
                    z=p['summary'][v]
                    total.update({v+'_'+k:y for k,y in z.items()if k!='rules'})
                    total[v+'_rules']+=len(z['rules'])
                    print('locked',u,v,z['win'],z['approved'],len(z['rules']),round(time.monotonic()-start,2),flush=True)
                    released(doc,pack,u,v)
        assert stamp==pins() and len({k for p in pack.values()for k in p['public']})==384
        OUT.mkdir(parents=True,exist_ok=False)
        print('sealed',put(LOCK,dict(job=os.environ['SLURM_JOB_ID'],pins=stamp,lessons=put(OUT/'lessons.json',pack),
                   totals=dict(total),seconds=time.monotonic()-start)),total)
        assert access()==(doc,pack)
if __name__=='__main__':
    os.umask(0o077);run()
