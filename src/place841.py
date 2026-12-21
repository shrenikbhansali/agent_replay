"""Same option list, same worked examples and same slots. Vary which list order receives help."""
import os,sys,sqlite3,collections,time
import couple833 as link
import joint674
from joint674 import view
from couple833 import ROOT,Path,hx,sha,put,load,old,gen,t,panel,design,memory,code,config,basic,practice,ARMS,VIEWS
OUT=ROOT/'results/program/841'
DOC=ROOT/'notes/841_pre.md'
def loc(m):return OUT/(m+'.json')
def pins(m):
    g=link.pins(m)
    assert load(link.loc(m))['sig']==g
    for p in (DOC,Path(__file__),Path(link.__file__),link.loc(m),Path(joint674.__file__)):
        g['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return g
def message(i,q,v):
    assert v in VIEWS
    names=old.state(i)[0]
    shown=names if v in 'FL'else names[::-1]
    assisted=v in 'RL'
    docs=basic.rank(i,q)if assisted else []
    s=old.message(q,shown,docs)
    if v in 'FL':assert s==basic.message(i,q,v)
    return s
cache=view(basic.cache,message=message)
questions=view(basic.questions,message=message)
def invariant(a,b):
    assert a!=b and len(a)==len(b)and collections.Counter(a)==collections.Counter(b)
def verify_inputs(index,table):
    fixed={}
    for k in index:
        seq={h:table[code(k,h)][1]for h in VIEWS}
        assert len({tuple(table[code(k,h)][2])for h in VIEWS})==1
        invariant(seq['D'],seq['F']);invariant(seq['R'],seq['L'])
        assert len(seq['D'])<len(seq['R'])
        for h in VIEWS:
            fixed[k,h]=hx([k,int(h in 'RL'),sorted(seq[h]),table[code(k,h)][2]])
    return fixed
def audit(m):
    start=time.monotonic();sig=pins(m)
    prev=load(link.loc(m))
    tr=panel.FixedSize(t.tokenizer(m));reads=[];bills=collections.defaultdict(list);audit=[]
    for i in range(4):
        idx,table=cache(tr,i);same=verify_inputs(idx,table)
        common=None
        for v in ARMS:
            a=config(m,'0',v)
            _,steps,cost=practice(a,i,(idx,table))
            viewmap={code(k,h):same[k,h]for k in idx for h in VIEWS}
            identity=hx([[viewmap[b]for b in g]for g in steps])
            ref=prev['bills'][v][i]
            for key in ('history','inventory','steps','n','new','old','outputs','distinct','schedule','order','labels','signs'):
                assert cost[key]==ref[key]
            keep={k:v1 for k,v1 in cost.items()if k not in ('policy','schedule','tensors','signs')}
            keep.update(individual=identity)
            if common is None:common=keep
            assert common==keep
            bills[v].append(cost)
        messages,routes=questions(a,i)
        total=0;wide=0
        assert len(messages)==prev['reads'][i]['distinct']==4*len(routes)
        for row in routes.values():
            x={h:gen.prepare(tr,messages[ref])for h,ref in row.items()}
            invariant(x['D'],x['F']);invariant(x['R'],x['L'])
            total+=sum(len(z)for z in x.values());wide=max(wide,max(len(z)for z in x.values()))
        assert wide+a.cap<3950
        reads.append(dict(data=hx(messages),index=hx(routes),n=len(routes),distinct=len(messages),inputs=total,maxin=wide))
        audit.append(common['individual'])
        print(m,i,cost['n'],cost['inputs'],cost['outputs'],cost['padded'],total,wide,round(time.monotonic()-start,2),flush=True)
    assert all(sum(z['steps']for z in b)==264 for b in bills.values())
    tr.check();assert sig==pins(m)
    p=loc(m);p.parent.mkdir(exist_ok=True,parents=True);assert not p.exists()
    print('verified',put(p,dict(sig=sig,bills=bills,reads=reads,individual=audit,job=os.environ['SLURM_JOB_ID'])))
if __name__=='__main__':
    os.umask(0o077)
    for m in sys.argv[1:]:audit(m)

