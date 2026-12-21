"""Represent the same agent-produced memory as text or as a read-only previous result."""
from anchor496 import ROOT,locked,sha,write,read,public,Path,os,sys,OUT as PRE,PREF,prompt as ordinary,utterance,hashed,tok
from schema_load import capture,extract,connect,SRC,OUT as INV
from sql_guard import bounded,stored_objects
from draftexec import solve,selftest
from scipy.optimize import linear_sum_assignment
from collections import defaultdict,Counter
import zipfile,tempfile,re,sqlite3,math,numpy as np
OUT=ROOT/'results/program/497';DOC=OUT/'cases.json'
WORD='prior_result'
PARTS=('NTQ','AJV')
def files():
    return [Path(__file__),ROOT/'notes/497_pre.md',PRE/'seal.json',PRE/'board.json',PRE/'responses.json',
        INV/'inventory_train.json']+[ROOT/'src'/(n+'.py')for n in
        ('anchor496','catalog495','project495','schema_load','sql_guard','draftexec','sql_write','drafts')]
def pins():return {str(p.relative_to(ROOT)):sha(p)for p in files()}
def load():
    d=read(DOC);assert d['input']==pins()
    return d
def used(q):return q is not None and bool(re.search(r'(?i)\b'+WORD+r'\b',q))
def extend(prev,q):
    if not prev or not used(q):return q
    body=prev.strip().removesuffix(';').rstrip()
    assert not used(prev)
    declaration=WORD+' AS (\n'+body+'\n)'
    h=re.match(r'\s*WITH\b(\s+RECURSIVE\b)?\s*',q,re.I)
    if h:return 'WITH '+('RECURSIVE 'if h[1]else '')+declaration+', '+q[h.end():]
    return 'WITH '+declaration+' '+q
class Describe:
    """Capture field labels under the same read-only limits as a normal execution."""
    def __init__(self,c):self.conn=c
    def __getattr__(self,x):return getattr(self.conn,x)
    def execute(self,q):
        cursor=self.conn.execute(q)
        self.names=[v[0]for v in cursor.description]if cursor.description else []
        return cursor
def export(c,q):
    if not q or used(q):return None
    t,a=solve(c,q)
    if a is None:return None
    s=extend(q,'SELECT * FROM '+WORD)
    receiver=Describe(c)
    try:tabs,rows=capture(receiver,s,execute=True,deny_sources=stored_objects(c))
    except (sqlite3.Error,sqlite3.Warning,ValueError,OverflowError,UnicodeError):return None
    if not tabs or not receiver.names:return None
    from draftexec import finger
    # Queries sensitive to unordered LIMIT, expression aliases, integer casts, etc. may not round-trip.
    if a!=finger(rows)or any(used(v)or '\n'in v or len(v)>256 for v in receiver.names):return None
    return dict(code=q,columns=receiver.names)
def transfer(z,r):
    # Match within database and corpus, on distinct roles when feasible.
    group=defaultdict(list);dest={}
    for uid,node in z.items():
        if r[node['prev']]:group[node['corpus'],node['db']].append(uid)
        else:dest[uid]=uid
    for label,ids in group.items():
        n=len(ids);mat=np.zeros((n,n))
        for i,u in enumerate(ids):
            for j,v in enumerate(ids):
                x,y=z[u],z[v]
                mat[i,j]=((n+1)**2*int(x['group']==y['group'])+(n+1)*int(r[x['prev']]==r[y['prev']])+
                    int(hashed('497|'+u+'|'+v)[:12],16)/2**48)
        l,s=linear_sum_assignment(mat)
        dest.update({ids[i]:ids[j]for i,j in zip(l,s)})
    assert Counter(dest.values())==Counter(z.keys())
    return dest
def record(entry,kind):
    if not entry:return ''
    key='The following SQL was tried on the previous turn. It may be wrong.\n'+entry['code']
    title='\nResult columns: '+', '.join(entry['columns'])
    return key+title+('\nYou may query this result directly as the table '+WORD+'.'if kind=='V'else
         '\nUse this program for reference only. No result table is available.')
def render(schema,text,before,kind,entry=None):
    assert kind in 'NTQAJV'
    context=[]if kind in 'NQ'else before
    base=ordinary(schema,text,context)
    if kind in 'NT'or not entry:return base
    left,end=base.split('\nSchema:\n',1)
    info='Use the previous turn to resolve references.\n'if kind=='Q'else ''
    return left+'\n'+info+record(entry,kind)+'\nSchema:\n'+end
def fixture():
    with tempfile.TemporaryDirectory()as td:
        p=Path(td)/'db.sqlite';c=sqlite3.connect(p);c.execute('CREATE TABLE t(a INTEGER,b INTEGER)')
        c.executemany('INSERT INTO t VALUES (?,?)',[(1,3),(2,4),(3,4)]);c.commit();c.close()
        reader=bounded(connect(p))
        prior='SELECT a AS z, b FROM t WHERE a>1;'
        assert export(reader,prior)['columns']==['z','b']
        assert not export(reader,'UPDATE t SET b=0')and not export(reader,'SELECT * FROM '+WORD)
        for q in ['SELECT z FROM prior_result','WITH x AS (SELECT * FROM prior_result) SELECT z FROM x',
                  'WITH RECURSIVE x AS (SELECT * FROM prior_result) SELECT z FROM x']:
            assert solve(reader,extend(prior,q))[1]==solve(reader,'SELECT a FROM t WHERE a>1')[1]
        assert not solve(reader,extend(prior,'DELETE FROM prior_result'))[1]
        assert not solve(reader,extend(prior,'SELECT * FROM prior_result; UPDATE t SET a=0'))[1]
        assert export(reader,'SELECT a,a FROM t')['columns']==['a','a:1']
        assert extend(prior,'SELECT * FROM t')=='SELECT * FROM t'
        assert export(reader,'SELECT a FROM t WHERE a>10')
        reader.close();stored_objects.cache_clear()
    print('fixtures passed',flush=True)
def prepare():
    from sql_write import pack
    selftest();fixture();assert not DOC.exists()
    z,replies=locked();assert sha(SRC)==public()['table']
    assert not any(used(s)for s in z['fields'].values())
    cases=z['cases'];future={};by=defaultdict(list);history={}
    for group,r in cases.items():
        for j,u in enumerate(r['ids'][1:],start=1):
            prev=r['ids'][j-1]
            future[u]=dict(group=group,db=r['db'],corpus=r['corpus'],prev=prev,j=j)
            by[r['db']].append(prev)
    assert len(future)==1952
    inventory={r['db']:r['sha']for r in read(INV/'inventory_train.json')}
    with tempfile.TemporaryDirectory()as temp,zipfile.ZipFile(SRC)as data:
        for b,g in by.items():
            p,sig=extract(data,b,Path(temp));assert sig==inventory[b]
            conn=bounded(connect(p))
            for u in g:history[u]=export(conn,replies[u]['sql'])
            conn.close();stored_objects.cache_clear();p.unlink()
    assert len(history)==len(future)
    perm=transfer(future,history);counts=Counter()
    pools=[{},{}];entries={}
    for u,r in future.items():
        v=perm[u];t=future[v]
        assert (r['db'],r['corpus'])==(t['db'],t['corpus'])
        a=history[r['prev']];b=history[t['prev']]
        assert bool(a)==bool(b)
        c=r['corpus'];counts[c+'_available']+=int(bool(a));counts[c+'_changed']+=int(a!=b)
        counts[c+'_foreign']+=int(t['group']!=r['group'])
        r['other']=v;msg=cases[r['group']]['messages'];j=r['j'];p={}
        for part,kinds in enumerate(PARTS):
            for kind in kinds:
                text=render(z['fields'][r['db']],msg[j],msg[:j],kind,b if kind=='J'else a)
                if kind=='T':assert text==z['prompts'][u]
                key=hashed('497|'+text)
                assert pools[part].setdefault(key,text)==text
                p[kind]=key
        if not a:assert p['A']==p['J']==p['V']==p['T']and p['N']==p['Q']
        entries[u]=p
    assert Counter(record(history[x['prev']],'A')for x in future.values())==Counter(
       record(history[future[y]['prev']],'J')for y in perm.values())
    print('cases',len(future),counts,'pools',list(map(len,pools)),flush=True)
    stats={}
    for m in ('olmo7','zd'):
        tr=tok(m);lengths={};charges={}
        for batch,pool in enumerate(pools):
            raw=pack(sorted(pool.items()),tr,3936)
            lengths.update({u:len(x)for u,x in raw})
        for kind in ''.join(PARTS):
            sizes=[lengths[v[kind]]for v in entries.values()]
            charges[kind]=[sum(sizes),max(sizes)]
        assert charges['A'][0]==charges['J'][0],charges
        stats[m]=charges;print(m,charges,flush=True)
    print(write(DOC,dict(input=pins(),status=counts,pools=pools,turns=future,keys=entries,exports=history,stats=stats)))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':fixture()
    else:prepare()
