"""Apply the same admissible policy family to each separately released pilot archive."""
from check432 import ROOT,OUT,checked,artifacts,pins,load,sha,read,write,pairs,fold,FOLDS
from rule423 import PRIMARY,flatten,make
import sys
def record(s,k,way):return OUT/f'policies_{s}_{k}_{way}.json'
def sources(s):
    return pins(s)|{p.name:sha(p)for p in [ROOT/'src'/(x+'.py')for x in ('rule423','rule432','querybasis','graph_tasks')]}
def run(s,k,way):
    k=int(k);b=load(k,way);data=checked(s,k,way,b)
    I=pairs(b);P=[u for u in I if u in b.A]
    doc=make(b,*flatten(data,I,P))
    p=record(s,k,way);assert not p.exists()
    print('locked',s,k,way,len(I),len(P),len(doc['deploy']),doc['choice'],write(p,
        dict(files=sources(s),inputs=sha(artifacts(s,k,way)),release=b.release,public=b.pub,**doc)),flush=True)
def decisions(s,k,way,b):
    r=read(record(s,k,way))
    assert r['files']==sources(s)and r['release']==b.release and r['inputs']==sha(artifacts(s,k,way))
    assert r['ids']==pairs(b)and r['public']==b.pub and r['primary']==PRIMARY
    return r
if __name__=='__main__':run(*sys.argv[1:])

