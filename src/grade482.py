"""Cross each locked response with both physical databases. Evaluator only."""
from seal482 import ROOT,locked,output,POLICIES,SEEDS,board,assignments,load,sha,read,write,Path,os,sys
from install480 import worlds,SRC,SQL
from catalog480 import rename,names,slots
from queryoracle import lookup,checks
from draftexec import solve,selftest,stored_objects
from schema_load import capture
from querystats import dump,csvfile
from collections import Counter,defaultdict
import numpy as np,re,zipfile,sqlite3
class Reads:
    """Track compile-time column reads while delegating every decision to the normal guard."""
    def __init__(self,c):self.c=c;self.seen=set()
    def set_authorizer(self,allow):
        if allow is None:return self.c.set_authorizer(None)
        def check(kind,x,y,db,source):
            z=allow(kind,x,y,db,source)
            if z==sqlite3.SQLITE_OK and kind==sqlite3.SQLITE_READ:
                self.seen.add((str(x).lower(),str(y).lower()))
            return z
        return self.c.set_authorizer(check)
    def __getattr__(self,k):return getattr(self.c,k)
def template(q):
    t=re.sub(r"""'(?:''|[^'])*'|"(?:[^"]|"")*"|\b[0-9]+(?:\.[0-9]+)?\b""",' ? ',q)
    return ' '.join(re.findall(r"\w+|[^\s;]",t.lower()))
def passed(truth,fp):return int(bool(truth is not None and fp is not None and fp[truth[0]]==truth[1]))
def inspect(truth,ref,approve,caches,original,installation):
    truth_fp=solve(original,ref)[1]
    if truth is None:assert truth_fp is None
    else:assert passed(truth,truth_fp)
    key=template(ref)
    diag=dict(scored=int(truth is not None),read=-1,translated=-1,flip=-1,
              repeat=int(any(key==template(s)for s in approve)))
    if not truth:return diag
    audit=Reads(original)
    capture(audit,ref,execute=False,deny_sources=stored_objects(original))
    diag['read']=int(any((installation['table'].lower(),p.lower())in audit.seen for p in installation['pair']))
    converted=[rename(ref,m)for m in assignments(installation)]
    y=[[passed(truth,c(q)[1]) for c in caches]for q in converted]
    diag['translated']=int(y[0][0]and y[1][1])
    if diag['translated']:diag['flip']=int(not (y[0][1]and y[1][0]))
    return diag
def metrics(y,valid,q):
    a,b=y[0];c,d=y[1]
    p=(a+d)/2;w=(b+c)/2
    return dict(acc=p,cross=w,alignment=p-w,both=a*d,any=max(a,d),correct_only=(a*(1-b)+d*(1-c))/2,
       reversed=(b*(1-a)+c*(1-d))/2,changed=float(q['sql'][0]!=q['sql'][1]),
       uses=sum(bool(names(t)&set(slots))for t in q['sql'])/2,
       valid=(valid[0][0]+valid[1][1])/2,valid_gap=(valid[0][0]+valid[1][1]-valid[0][1]-valid[1][0])/2,
       inp=sum(q['inp'])/2,out=sum(q['out'])/2)
def measure(actors,prog,public,separate=None):
    v,g,x,inst=board()
    truth,_=lookup('7',4);gold=read(SQL/'answers_train.json')
    assert sha(SRC)==v['table']
    status=Counter();spent=0;diagnostics=[];flat=defaultdict(list);nameset=POLICIES if separate is None else separate
    with zipfile.ZipFile(SRC)as z:
        for db,t in inst.items():
            with worlds(z,db,t)as (n,l,r):
                def solver(c):
                    memo={}
                    def go(q):
                        nonlocal spent
                        if q not in memo:
                            m,y=solve(c,q);memo[q]=(m[0],y)
                            spent+=int(q is not None)
                        return memo[q]
                    return go
                caches=[solver(l),solver(r)]
                prev=[x['approved'][u]for u in public['source'][db]['ids']]
                for u in g[db]['future']:
                    goal=truth[u]
                    answers={}
                    for k in actors:
                        for label in nameset:
                            q=prog[k][u][label]
                            items=[[f(t0)for f in caches]for t0 in q['sql']]
                            for i in range(2):status[(k,label,items[i][i][0])]+=1
                            valid=[[int(a is not None)for s,a in v0]for v0 in items]
                            y=[[passed(goal,a)for s,a in v0]for v0 in items]
                            m=metrics(y,valid,q)
                            assert m['alignment']==m['correct_only']-m['reversed']
                            if label=='N':assert m['alignment']==m['changed']==m['valid_gap']==0
                            for a,b in m.items():flat[k,label,a].append(b)
                    diag=inspect(goal,gold[u]['query'],prev,caches,n,t)
                    diagnostics.append(dict(u=u,db=db,sides=t['sides'],**diag))
    data={k:np.array(v,dtype=float)for k,v in flat.items()}
    assert len(diagnostics)==len(public['index'])==len({r['u']for r in diagnostics})
    return data,diagnostics,status,spent
def tables(d,data,diag,actors,policies=POLICIES,comparisons=('HN','KH','KL','LQ','LO','QO')):
    by=np.array([r['db']for r in diag])
    primary=np.array([r['sides']==2 for r in diag])
    panels={'primary':primary,'single':~primary,
        'reads':primary&np.array([r['read']==1 for r in diag]),'flip':primary&np.array([r['flip']==1 for r in diag]),
        'new_flip':primary&np.array([r['flip']==1 and not r['repeat'] for r in diag])}
    draws=[];effects={};group=sorted(set(k[0]for k in actors));fields=sorted({p[2]for p in data})
    for mask,pop in ((primary,'primary'),(panels['flip'],'flip'),(~primary,'single')):
        if not mask.any():continue
        for k in actors:
            for p in policies:
                draws.append(dict(panel=pop,actor=k,policy=p,n=int(mask.sum()),**{f:float(data[k,p,f][mask].mean())for f in fields}))
    csvfile(d/'draws.csv',draws);csvfile(d/'subgroups.csv',diag)
    for v0 in group:
        who=[k for k in actors if k.startswith(v0)]
        for f in fields:
            for p in policies:effects[f'{v0}_{p}_{f}']=np.stack([data[j,p,f]for j in who]).mean(0)
            for p,q in comparisons:effects[f'{v0}_{p}-{q}_{f}']=effects[f'{v0}_{p}_{f}']-effects[f'{v0}_{q}_{f}']
    if group==['D','M']:
        for t in list(effects):
            if t.startswith('D_'):effects['M-'+t]=effects['M'+t[1:]]-effects[t]
    for name,mask in panels.items():
        if mask.any():
            a=dump(d,name,by,mask,effects)
            print('panel',name,int(mask.sum()),len(set(by[mask])),flush=True)
    return {name:int(mask.sum())for name,mask in panels.items()}
def run(m,stage):
    d=output(m,stage);s,prog=locked(m,stage);assert not (d/'graded.json').exists()
    selftest();actors=s['actors']
    data,diag,status,spent=measure(actors,prog,load())
    panels=tables(d,data,diag,actors)
    csvfile(d/'status.csv',[dict(actor=k,policy=v,result=tag,n=c)for (k,v,tag),c in sorted(status.items())])
    np.savez_compressed(d/'raw.npz',**{'_'.join(k):v for k,v in data.items()})
    print('record',write(d/'graded.json',dict(files={p.name:sha(p)for p in [d/'raw.npz',*sorted(d.glob('*.csv'))]},
       code=sha(Path(__file__)),seal=sha(d/'seal.json'),oracle=checks('7',4),panels=panels,installed_executions=spent)))
def fixture():
    selftest()
    with sqlite3.connect(':memory:')as db:
        db.execute('CREATE TABLE t(a int, b int)')
        r=Reads(db)
        capture(r,'select a from t')
        assert ('t','a')in r.seen and ('t','b')not in r.seen
    from itertools import product
    for a,b,c,d in product(range(2),repeat=4):
        x=metrics([[a,b],[c,d]],[[1,1],[1,1]],dict(sql=['SELECT field_a','SELECT field_b'],inp=[1,1],out=[2,2]))
        assert x['alignment']==(a+d-b-c)/2==x['correct_only']-x['reversed']
        assert x['both']==int(a+d==2)
    print('passed all 16 two-installation outcomes and read audit')
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':fixture()
    else:run(*sys.argv[1:])
