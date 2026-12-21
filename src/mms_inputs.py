"""Build the external deployment tables with only the public interface, request and source archive."""
import numpy as np,sys,argparse,time
from types import SimpleNamespace
from functools import lru_cache
from mms_cases import PUB,CAT,MENU,OUT,ROOT,KEYS,read,write,hashid,sha
from agent_signals import represent
import graph_baseline,compiled_rules,transfer_program,graph_public
from graph_engine import Board,AREACODES,defs as old_defs,boards as original
from graph_public import nodequestion,edgequestion
from transfer_program import mapping,transport,load_issued
from api_bank import completed
from live_data import label
AREA='mms'
NOTE=ROOT/'notes/289_mms_pre.md'
ARMS=ROOT/'notes/289_mms_arms.md'
PINS=('mms_cases','mms_inputs','compiled_rules','rule_program','transfer_program','agent_signals','live_data',
      'live_policy','graph_store','graph_engine','graph_public','graph_baseline','profile_schedule','solver_data','graph_tasks')
def prepfiles(view):
    return [ROOT/'src'/f'{k}.py'for k in PINS]+[NOTE,ARMS,PUB,CAT]+([MENU]if view=='short'else [])
@lru_cache(maxsize=8)
def defs(area):
    if area!=AREA:return old_defs(area)
    return read(CAT)
def install():
    # Only extend the registry in this process, never alter a source library or model checkpoint.
    for lib in (graph_baseline,compiled_rules,transfer_program,graph_public):lib.defs=defs
def full_menu(u):
    return tuple(sorted(defs(AREA),key=lambda k:hashid('order289|'+u+'|'+k)))
def public(which,view):
    install()
    assert which in KEYS and view in ('full','three','short')
    records=read(PUB)
    menus=read(MENU)if view=='short'else None
    db=defs(AREA)
    names=tuple(sorted(db))
    pos={w:i for i,w in enumerate(names)}
    okay=np.array([[bool(set(db[i]['outputs'])&set(db[j]['inputs'])) for j in names]for i in names])
    bs={}
    for u,r in records.items():
        n=3 if view=='three'else r['n']
        opts=tuple(menus[u])if menus is not None else full_menu(u)
        assert len(opts)==(n+4 if menus is not None else len(names))
        k=np.array([pos[w]for w in opts])
        ids=k[:,None]*len(names)+k[None,:]
        bs[u]=Board(u,r[which],n,opts,ids,okay[np.ix_(k,k)],names)
    return bs
def location(which,view,src):
    return OUT/f'ingredients289_{which}_{view}_{src}'
def default():
    return [SimpleNamespace(model='olmo'+m,area=a,practice='off',serve='both',tag='a',seed=286)for m in '17'for a in 'mh']
def descriptor(m,a,method,tag='a',seed=286):
    return SimpleNamespace(model='olmo'+m,area=a,practice=method,serve='both',tag=tag,seed=seed)
def pointer(s):return s.model+'_'+s.area+'_'+s.practice
def transfer_memory(bs,st,a):
    area=AREACODES[a]
    old=original(area,'stream')
    key,query=represent([old[u].q for u in st.keys],[b.q for b in bs.values()])
    w=mapping(area,AREA)
    assert list(sorted(defs(area)))==list(next(iter(old.values())).names)
    assert not np.count_nonzero(st.shared)
    x=transport((query@key.T)@st.records,w)
    rows=[vote[b.ids]for vote,b in zip(x,bs.values())]
    return np.stack(rows)if len({v.shape for v in rows})==1 else rows
def emit(which,view,agents,src):
    tick=time.monotonic()
    bs=public(which,view)
    pr=location(which,view,src)
    data={}
    files={p.name:sha(p)for p in prepfiles(view)}
    names=[];systems=[];origin={}
    for a in agents:
        name=pointer(a)
        z=load_issued(a)
        systems.append(z);names.append(name)
        data['M'+name]=transfer_memory(bs,z,a.area)
        p=completed(label(a))
        origin[name]=dict(state=sha(p/'stage3.json'),record=sha(p/'memory3.npz'),source=sha(p/'done.json'))
    lex=np.stack([graph_baseline.lexical(b,AREA)for b in bs.values()])if view!='short'else None
    if view=='short':
        # Boards differ in menu length. Use the original 33x33 action space for all storage.
        arrays={p:np.zeros((len(bs),33,33))for p in ['LEX',*['R'+k for k in names],*['M'+k for k in names]]}
        for i,(u,b)in enumerate(bs.items()):
            mat=compiled_rules.rulebook(b,AREA)
            ix=np.ix_([list(full_menu(u)).index(k)for k in b.menu],[list(full_menu(u)).index(k)for k in b.menu])
            arrays['LEX'][i][ix]=graph_baseline.lexical(b,AREA)
            for j,name in enumerate(names):
                arrays['R'+name][i][ix]=mat.emit(systems[j].program)
                arrays['M'+name][i][ix]=data['M'+name][i]
        data=arrays
    else:
        data['LEX']=lex
        for name in names:data['R'+name]=np.empty_like(lex)
        for idx,(u,b)in enumerate(bs.items()):
            mat=compiled_rules.rulebook(b,AREA)
            for j,name in enumerate(names):data['R'+name][idx]=mat.emit(systems[j].program)
    for k,v in data.items():assert v.shape==(len(bs),33,33)and np.isfinite(v).all()
    save=pr.with_suffix('.npz')
    if save.exists():
        with np.load(save)as f:assert set(data)==set(f.files)and all(np.array_equal(f[k],t)for k,t in data.items())
    else:np.savez_compressed(save,**data)
    h=write(pr.with_suffix('.json'),dict(which=which,view=view,source=src,origin=origin,keys=list(bs),sha=sha(save),inputs=files))
    print('compiled',which,view,src,len(bs),len(names),save.stat().st_size,h,round(time.monotonic()-tick,2),flush=True)
def fields(which,view,src,what=None):
    bs=public(which,view);pr=location(which,view,src)
    info=read(pr.with_suffix('.json'))
    assert info['inputs']=={f.name:sha(f)for f in prepfiles(view)}
    assert info['keys']==list(bs)and info['which']==which and info['view']==view and info['source']==src
    path=pr.with_suffix('.npz')
    assert info['sha']==sha(path)
    with np.load(path)as t:
        out={k:t[k]for k in t.files if what is None or k in what}
    if what is not None:assert set(what)==set(out)
    return bs,out
def question(b,i,j):
    caps=graph_public.captions(AREA)
    x=caps[b.menu[i]]
    if i==j:return nodequestion(b.q,x)
    return edgequestion(b.q,x,caps[b.menu[j]])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('which',choices=KEYS)
    p.add_argument('view',choices=['full','three','short','all'])
    p.add_argument('--adapter',nargs=3)
    q=p.parse_args()
    agents=default()if not q.adapter else [descriptor(*q.adapter)]
    src='static'if not q.adapter else pointer(agents[0])
    for view in (['full','three','short']if q.view=='all'else[q.view]):emit(q.which,view,agents,src)
