"""Dry-run the acquisition replay on constructed tables with no model answers."""
import ms_stage as stage
from ms import *

def fixture(sid,b,m):
    y=np.arange(N)<m
    old=np.arange(N)[None,:]%12<np.array([5,9])[:,None]
    g=generator(sid,b)
    count=0;rec=[]
    try:
        q=next(g)
        while True:
            count+=1
            if len(q.current):
                ans=y[q.current]
                rec.append(dict(phase=q.phase,slot=b,wave=count,idx=q.current.copy(),errors=ans))
            else:
                ans=old[:,q.previous]
                for i,x in enumerate(ans):
                    rec.append(dict(phase=q.phase,slot=2+i,wave=count,idx=q.previous.copy(),errors=x))
            q=g.send(ans)
    except StopIteration as stop:r=stop.value
    report=dict(rounds=r.rounds,cost=r.cost,H=r.H,L=r.L,c=r.c,h=r.h,C=r.C,j=r.j,
                current=N-r.h,est=r.fractions.tolist(),found=r.successes.tolist(),total=r.total_errors)
    paid=stage.replay(sid,b,rec,report)
    return paid


if __name__=='__main__':
    n=0
    for sid in range(len(STREAMS)):
        for b in (0,1):
            for m in [0,1,2,7,27,160,432,760,1500,2000,6000,12000,19000,35000,48500,50000]:
                paid=fixture(sid,b,m)
                assert paid['cost']<=N and paid['rounds']<=4
                n+=1
    print('verified',n)
    bands=stage.intervals(fixture(6,1,88))
    assert len(bands)==12
    print('example',bands[0])
