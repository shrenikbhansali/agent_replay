"""Private second-stage attempts after all students for one replicate have frozen."""
from teacher448 import *
from replay448 import location,verified,choose
def second(s,k):return OUT/f'stage2_{s}_{k}.json'
def inputs(b,s,k):
    return dict(start=b.proof,students={v:sha(location(opts(s,v,k)))for v in ARMS},
          code={h:sha(ROOT/'src'/f'{h}.py')for h in ('trial448','teacher448','replay448')})
def attempted(types,j,u):
    # Invalid teacher outputs spend no grade. No other teacher attempt is repeated.
    if types[u]=='free':return 1
    if types[u]=='empty':return None
    return 0 if j[u]==0 else (1 if j[u]==1 else None)
def stage(b,j,gold,r,c,h):
    types,ans=choose(b,r,c,h)
    z=[]
    A=set(b.A)
    for u in b.U:
        v=attempted(types,j,u)
        if v==1:
            assert u not in A and ans[u] is not None
            if correct(gold,u,ans[u]):z.append(u)
        elif v==0:assert win(b.t,u)is not None
        else:assert u not in A
    return z
def run(s,k):
    k=int(k)
    assert not second(s,k).exists()
    b,j,t=inspect(s,k)
    # Verify every assignment's public model and reproduce its decisions before any second-stage outcomes.
    result={}
    files=inputs(b,s,k)
    for v in ARMS:
        a=opts(s,v,k)
        r=verified(a,b,True)
        for c,h in itertools.product('MH','SV'):result[v+c+h]=stage(b,j,t,r,c,h)
        del r
    assert set(result)==set(CELLS)
    print('second',s,k,write(second(s,k),dict(source=files,wins=result)),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
