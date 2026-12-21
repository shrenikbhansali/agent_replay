"""353. Keep evaluation private to a one-commitment-per-question interface. Grade dev in a later job."""
from drafts import HOME,ROOT,sha,read
from reviewdata import location
import draftexec,reviewcheck
import numpy as np
def source(m,width):
    return [HOME/'oracle.json',HOME/f'fp_{m}.json'if width==4 else location(m)/'private.json']
def lookup(m,width):
    a,b=source(m,width);truth=read(a);fp=read(b)
    assert truth['files']==draftexec.deps('oracle')
    if width==4:assert fp['files']==draftexec.deps(m)
    else:
        assert width==6
        assert fp['files']==reviewcheck.evidence(m)and fp['candidates']==sha(location(m)/'items.json')
    assert fp['sqlite']==truth['sqlite']and set(fp['items'])==set(truth['items'])
    return truth['items'],fp['items']
def grader(b):
    t,f=lookup(b.m,b.width);pos=0
    def answer(start,chosen):
        nonlocal pos
        assert start==pos and pos+len(chosen)<=b.n
        labels=[]
        for i,j in enumerate(chosen,start):
            u=b.ids[i];assert -1<=j<b.width
            if j<0:
                assert not any(f[u])
                labels.append(0);continue
            q=f[u][j];assert q is not None
            labels.append(int(t[u]is not None and q[t[u][0]]==t[u][1]))
        pos+=len(chosen)
        return np.array(labels,np.int64)
    return answer
def checks(m,w):return {q.name:sha(q)for q in source(m,w)}
