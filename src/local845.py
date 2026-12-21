"""Exactly one earlier API changes its last rehearsal while the other 49 do not."""
import os,sys,sqlite3,collections,itertools,functools,time
import serve834 as prior
from serve834 import ROOT,Path,hx,sha,put,load,panel,src,t,gen,design
OUT=ROOT/'results/program/845'
DOC=ROOT/'notes/845_pre.md'
GROUPS=('N0','I00','N1','I01')+tuple('I%02d'%i for i in range(2,37))+('G1','G2','G3')
assert len(GROUPS)==42
def path(m):return OUT/(m+'.json')
def parts(pair):
    i=int(pair)
    assert 0<=i<21 and str(pair)=='%02d'%i
    return GROUPS[2*i:2*i+2]
def sign_order(group):
    return tuple(sorted('PM',key=lambda s:hx(['order845',group,s])))
def config(m):
    assert m in ('olmo1','olmo7')
    return src.config(m,'0','B')
def pins(m):
    a=config(m)
    s=prior.pins(a);p=prior.dest(a)/'checked.json'
    d,meta=prior.origin(a,load(p)['job'])
    assert load(p)['digest']==sha(d/'sealed.json')
    w=prior.prior.path(d,2)
    assert sha(w)==meta['adapters'][2]
    for v in (DOC,Path(__file__),p,d/'sealed.json'):
        s['files'][str(v.resolve().relative_to(ROOT))]=sha(v)
    s['parent']=dict(path=str(w.relative_to(ROOT)),digest=sha(w))
    return s
@functools.lru_cache(None)
def mapping():
    z=src.memory(3)
    calendar={hx(x['action']):x['at']for x in z}
    assert collections.Counter(calendar.values())=={0:12,1:13,2:12,3:13}
    labels=sorted(calendar,key=lambda u:(calendar[u],u))
    assert len(labels)==50 and calendar[labels[36]]==2 and calendar[labels[37]]==3
    return labels,calendar
def policy(group,side):
    assert group in GROUPS and side in ('P','M')
    if group[0]=='N':return {}
    if group[0]=='I':
        i=int(group[1:])
        return {mapping()[0][i]:1 if side=='P'else -1}
    name=('X'if side=='P'else'Y')+group[-1]
    return {k:r['sign']for k,r in design.assignments(name).items()}
def receipt(acts,plan,counts):
    return dict(acts=acts,schedule=hx(plan),steps=len(plan),totals=counts)
def build(table,index,group,side):
    baseline=src.dispatch(3,'B');acts=policy(group,side)
    assert len(acts)==dict(I=1,N=0,G=36)[group[0]]
    steps=[];total=collections.Counter();affected=collections.Counter()
    active=set()
    for j,batch in enumerate(baseline):
        out=[]
        for k,h in batch:
            api=hx(index[k]['action']);s=acts.get(api)
            if s is not None:
                assert index[k]['at']<3
                active.add(api);affected[api]+=1
                h='DL'[int(h in 'RL')]if s==1 else 'FR'[int(h in 'RL')]
            out.append((k,h))
        assert len(out)==16
        # Within an optimizer update the complete multiset of logical tokens and targets stays fixed.
        split=collections.defaultdict(list)
        for (key,b),(k,h)in zip(batch,out,strict=True):
            assert key==k and (h in 'RL')==(b in 'RL')
            if b!=h:assert hx(index[k]['action'])in acts
            split[k].append(h)
        assert len(split)==8 and all(''.join(sorted(g))in ('DL','FR')for g in split.values())
        assert all(sum(h in views for _,h in out)==8 for views in ('FL','RL'))
        if group[0]=='G':
            other=('X'if side=='P'else'Y')+group[1:]
            assert out==src.dispatch(3,other)[j]
        if group[0]=='N':assert out==batch
        if group[0]!='I':assert collections.Counter(h for _,h in out)==dict.fromkeys(src.VIEWS,4)
        ids=[src.code(k,h)for k,h in out]
        cost=t.batchcost([table[k]for k in ids])
        total.update(cost)
        total.update(['type_'+h for _,h in out])
        steps.append(ids)
    assert active==set(acts)and len(steps)==78 and total['n']==1248
    assert all(n in (16,18,20)for n in affected.values())
    total.update(focal=sum(affected.values()))
    return steps,receipt(acts,steps,dict(total))
def both(table,index,g):
    variants={s:build(table,index,g,s)for s in 'PM'}
    a,b=(variants[s][0]for s in 'PM')
    changes=0
    for e,f in zip(a,b,strict=True):
        for x,y in zip(e,f,strict=True):
            assert table[x][2]==table[y][2]
            if x!=y:
                changes+=1
                assert x[:-1]==y[:-1] and table[x][1]!=table[y][1]
        assert sum(len(table[x][1])for x in e)==sum(len(table[y][1])for y in f)
    assert changes==variants['P'][1]['totals']['focal']==variants['M'][1]['totals']['focal']
    assert variants['M'][1]['acts']=={k:-v for k,v in variants['P'][1]['acts'].items()}
    return variants
def check_table(table,index):
    for k in index:
        def bag(h):return collections.Counter(table[src.code(k,h)][1])
        assert bag('D')+bag('L')==bag('F')+bag('R')
def read(m):
    p=path(m);s=load(p)
    assert s['sig']==pins(m)and s['groups']==list(GROUPS)and s['apis']==mapping()[0]
    assert len(s['plans'])==len(GROUPS)
    return s,sha(p)
def audit(m):
    sig=pins(m);tr=panel.FixedSize(t.tokenizer(m));index,table=src.cache(tr,3)
    check_table(table,index)
    ref=load(src.loc(m))
    plans={};patterns=collections.Counter();start=time.monotonic()
    for g in GROUPS:
        obj=both(table,index,g)
        plans[g]={s:r for s,(_,r)in obj.items()}
        for s,(steps,r)in obj.items():
            bill=ref['bills']['B'][3]
            for k,h in [('inp','inputs'),('out','outputs'),('n','n')]:assert r['totals'][k]==bill[h]
            if g[0]!='I':
                k='B'if g[0]=='N'else ('X'if s=='P'else'Y')+g[-1]
                v=ref['bills'][k][3]
                assert hx(steps)==v['schedule']and r['totals']['padded']==v['padded']
            patterns[(g[:1],r['totals']['focal'])]+=1
    assert {next(iter(plans[g]['P']['acts']))for g in GROUPS if g[0]=='I'}==set(mapping()[0][:37])
    msgs,routes=src.questions(config(m),3)
    assert hx(msgs)==ref['reads'][3]['data']and hx(routes)==ref['reads'][3]['index']
    assert len(routes)==900 and len(msgs)==3600
    tr.check();assert sig==pins(m)
    print(m,'branches',patterns,'time',round(time.monotonic()-start,2),flush=True)
    p=path(m);p.parent.mkdir(exist_ok=True,parents=True);assert not p.exists()
    print('verified',put(p,dict(sig=sig,apis=mapping()[0],groups=list(GROUPS),plans=plans,
          inspection=ref['reads'][3],job=os.environ['SLURM_JOB_ID'])),flush=True)
    read(m)
if __name__=='__main__':
    os.umask(0o077)
    for m in sys.argv[1:]:audit(m)

