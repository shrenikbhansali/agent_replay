"""Find disjoint and identifiable pairs from earlier accepted actions only."""
from history480 import ROOT,OUT,HIST,SRC,SPLIT,load,hashed,sha,write,read
from pathlib import Path
from collections import Counter,defaultdict
import zipfile,itertools,re,json,sys,os
CAT=OUT/'public_catalog.json'
slots=('field_a','field_b')
pieces=re.compile(r"""(?:'(?:[^']|'')*'|/\*.*?(?:\*/|\Z)|--[^\n]*|"(?:[^"]|"")*"|\x60[^\x60]*\x60|\[[^\]]*]|\b[a-zA-Z_]\w*\b)""",re.S)
def symbol(token):
    if token.startswith(("'","/*","--")):return ''
    return (token[1:-1] if token[0]in ('"','[',chr(96))else token).lower()
def rename(q,d):
    table={k.lower():v for k,v in d.items()}
    def change(m):
        key=symbol(m[0]);z=table.get(key)
        if z is None:return m[0]
        return m[0][0]+z+m[0][-1] if m[0][0] in ('"','[',chr(96))else z
    return pieces.sub(change,q)
def names(q):return {k for t in pieces.findall(q or '')if(k:=symbol(t))}
def keys():
    with zipfile.ZipFile(SRC)as z:
        s=json.loads(z.read('spider_data/tables.json'))
    out={}
    for r in s:
        allkeys=set(r['primary_keys'])|{n for p in r['foreign_keys']for n in p}
        out[r['db_id']]={r['column_names_original'][j][1].lower()for j in allkeys}
    return out
def rankpairs(db,fields,exclude,actions):
    tables=fields['tables'];freq=Counter(n.lower()for t,cols in tables for n,k in cols)
    forbid=exclude|{t.lower()for t,_ in tables}
    observed={u:names(q) for u,q in actions.items()}
    allnames=set(freq)|forbid|{x for n in observed.values()for x in n}
    if allnames.intersection(slots):return []
    def eligible(n):return freq[n.lower()]==1 and n.lower()not in forbid and bool(re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*',n))
    found=[]
    for t,cols in tables:
        for (a,k),(b,g)in itertools.combinations(cols,2):
            if k!=g or not eligible(a)or not eligible(b):continue
            by=[[],[]];mixed=[]
            for u,toks in observed.items():
                x,y=a.lower()in toks,b.lower()in toks
                if x and y:mixed.append(u)
                elif x or y:by[int(y)].append(u)
            sides=sum(map(bool,by))
            if not sides:continue
            cnt=sum(map(len,by))
            found.append(dict(table=t,pair=[a,b],kind=k,unique=by,both=mixed,sides=sides,n=cnt,
                              tie=hashed('480|'+db+'|'+t+'|'+a+'|'+b)))
    return sorted(found,key=lambda z:(-z['sides'],-z['n'],z['tie']))
def scan():
    v,g,x=load();d=keys();catalog={};w=v['work'];app=x['approved']
    dist=Counter();nq=Counter();supports=Counter()
    for db,z in g.items():
        actions={u:app[u]for u in z['early']if u in app}
        opts=rankpairs(db,v['fields'][db],d[db],actions)
        catalog[db]=opts
        n=len(z['future']);s=opts[0]['sides']if opts else 0
        dist[s]+=1;nq[s]+=n
        if opts:supports[opts[0]['n']]+=1
        print('db',db,'hist',len(z['early']),len(actions),'future',n,'options',len(opts),s,opts[0]['n']if opts else '-')
    print('databases',dict(dist),'requests',dict(nq),'support',dict(sorted(supports.items())))
    print('frozen',write(CAT,dict(code=sha(Path(__file__)),history=sha(HIST),groups=sha(SPLIT),data=catalog)))
def data():
    v,g,x=load();z=read(CAT)
    assert z['code']==sha(Path(__file__)) and z['groups']==sha(SPLIT)and z['history']==sha(HIST)
    return v,g,x,z['data']
if __name__=='__main__':
    os.umask(0o077)
    assert rename("""select A,[a],"A",'A',b /*a*/ FROM tbl -- a""",dict(a='field_a',b='field_b'))=="""select field_a,[field_a],"field_a",'A',field_b /*a*/ FROM tbl -- a"""
    scan()
