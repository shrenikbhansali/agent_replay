"""Freeze the learned selectors for all memory allocations before outcome replay."""
from contrastpanel import ROOT,read,write,sha,public,source,datafile,replay,learn,NS
from check439 import verified,GREEDY,SLOTS,HERE,manifest
import itertools,sys
def labels(g):
    rows=GREEDY[g]
    shared=tuple(SLOTS[x]for x in rows)
    separate=tuple(''.join(SLOTS[x][j]for j,x in enumerate(z))for z in itertools.permutations(rows))
    assert len(set(shared+separate+(rows,)))==10
    for j in range(3):assert sorted(x[j]for x in 2*shared)==sorted(x[j]for x in separate)
    return shared,separate,rows
def parent(s,k,g):return HERE/f'panels_{s}_{k}_{g}'
def setup(s,k,g):
    same,diff,greedy=labels(g)
    panels={v+'_'+h:[v+'.'+r for r in h]for v in 'DM'for h in same+diff+(greedy,)}
    keys=list(dict.fromkeys(i for z in panels.values()for i in z))
    d=parent(s,k,g);t=verified(s,k)
    body={r:t[r]for r in keys}
    assert len(body)==18
    plan=source(s)+[manifest(s,k),datafile(s),ROOT/'notes'/'374_select_pre.md']+[ROOT/'src'/(p+'.py')for p in
         ('contrastpanel','retune','versiontests','querybasis','graph_tasks','panelverify','panel439','check439','call439')]
    return NS(s=s,k=k,g=g,d=d,body=body,keys=keys,panels=panels,dep=set(),w=public(),
        inputs={p.name:sha(p)for p in plan},record=d/'public.json',f=d/'sealed.json',choice=d/'policy.json')
def run(s,k):
    for g in GREEDY:
        a=setup(s,k,g)
        a.d.mkdir(exist_ok=True)
        assert not any(p.exists()for p in (a.record,a.f,a.choice))
        r,f=replay(a)
        print('sealed',write(a.record,r),write(a.f,dict(inputs=a.inputs,fp=f)),flush=True)
        z=learn(a,r)
        print('frozen',s,k,g,write(a.choice,dict(inputs=a.inputs,data=sha(a.record),panels=z)),flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
