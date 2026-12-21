"""Freeze aligned and reversed deployment contexts before any execution of new programs."""
from board486 import ROOT,SEP,layouts,valid,read,write,sha,Path,sys,os,tok
from board469 import DOC as LOCAL,load as local
from board482 import DOC as FIELD,load as field
from native483 import DOC as NATIVE,load as native
from drafts import hashed
from collections import Counter
OUT=ROOT/'results/program/487';DOC=OUT/'screen.json'
def files():
    # Two manifests with the same basename. The content digests are all pinned by relative path.
    return [Path(__file__),ROOT/'notes/487_pre.md',LOCAL,FIELD,NATIVE]+[ROOT/'src'/(x+'.py')for x in
                     ('board469','board482','board486','native483','sql_write')]
def pins():return {str(p.relative_to(ROOT)):sha(p)for p in files()}
def load():
    z=read(DOC);assert z['files']==pins()
    return z
def direct(q):
    t,rest=q.split('\nSchema:\n',1)
    a,b=rest.rsplit('\nQuestion: ',1)
    return SEP.join([t,'Schema:\n'+a,'Question: '+b])
def make():
    from sql_write import pack
    a=local();b=field();c=native()
    pool={};tasks={};pairs=[]
    def key(text):
        k=hashed('487|'+text)
        assert pool.setdefault(k,text)==text
        return k
    def pair(q):
        f,s=layouts(q);x=key(f);y=key(s)
        assert q.rsplit('\nQuestion: ',1)[1]==f.rsplit('\nQuestion: ',1)[1]==s.rsplit('\nQuestion: ',1)[1] and f!=s
        pairs.append((x,y));return {'F':x,'S':y}
    tasks['local']={u:pair(a['rows'][u]['prompt'])for u in a['ids']}
    for t in ('H0','H1'):tasks[t]={u:pair(b['pool'][nodes[t]])for u,nodes in b['index'].items()}
    for t in 'HJ':tasks[t]={u:pair(c['pool'][r['keys'][t]])for u,r in c['req'].items()}
    tasks['N']={u:key(direct(c['pool'][r['keys']['N']]))for u,r in c['req'].items()}
    assert len(pairs)==960+577*2+626*2
    print('counts',{k:len(v)for k,v in tasks.items()},len(pairs),len(pool),flush=True)
    stats={}
    for m in ('olmo7','zd'):
        tr=tok(m);p=pack(sorted(pool.items()),tr,3936)
        lengths=dict(p)
        bad=[(x,y)for x,y in pairs if not valid(lengths[x],lengths[y])]
        assert not bad,(len(bad),bad[:2])
        stats[m]=dict(count=len(pool),pairs=len(pairs),max=max(len(a)for k,a in p),tokens=sum(len(a)for k,a in p))
        print(m,stats[m],flush=True)
    print('locked',write(DOC,dict(tasks=tasks,pool=pool,files=pins(),stats=stats)))
if __name__=='__main__':
    os.umask(0o077);make()
