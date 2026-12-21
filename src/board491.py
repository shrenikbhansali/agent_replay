"""Keep the exact original history panel as a separate generation pass."""
from board487 import ROOT,LOCAL,FIELD,NATIVE,local,field,native,hashed,read,write,sha,Path,os,sys,tok
OUT=ROOT/'results/program/491';DOC=OUT/'tasks.json'
def paths():
    return [Path(__file__),ROOT/'notes/491_pre.md',LOCAL,FIELD,NATIVE]+[ROOT/'src'/(x+'.py')for x in
        ('board469','board482','board487','native483','sql_write')]
def pins():return {str(p.relative_to(ROOT)):sha(p)for p in paths()}
def load():
    z=read(DOC);assert pins()==z['files']
    return z
def make():
    from sql_write import pack
    a=local();b=field();c=native();other={};tasks={}
    def key(q):
        h=hashed('491|'+q);assert other.setdefault(h,q)==q
        return h
    tasks['local']={u:key(a['rows'][u]['prompt'])for u in a['ids']}
    for t in ('N','H0','H1'):
        tasks[t]={u:key(b['pool'][row[t]])for u,row in b['index'].items()}
    assert len(tasks['local'])==960 and len(tasks['N'])==577 and len(c['req'])==626
    batches=dict(native=c['pool'],diagnostic=other)
    stats={}
    for m in ('olmo7','zd'):
        tr=tok(m);stats[m]={}
        for label,q in batches.items():
            rows=pack(sorted(q.items()),tr,3936)
            stats[m][label]=dict(n=len(q),inp=sum(len(v)for u,v in rows),longest=max(len(v)for u,v in rows))
    print(stats,flush=True)
    print(write(DOC,dict(tasks=tasks,batches=batches,stats=stats,files=pins())))
if __name__=='__main__':
    os.umask(0o077);make()
