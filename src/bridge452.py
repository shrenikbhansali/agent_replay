"""Private assignment, public successes, batch commitments, then a separate grading job."""
import os
os.environ['OPENBLAS_CORETYPE']='Haswell'
from adapt452 import *
from execute437 import boards,sealed,AREA,output,N
from trial437 import GRADE
import secrets
STORE=AREA.parent/'adaptive452'
KEY=STORE/'marks.json'
LOG=STORE/'book.json'
HASH=BASE/'seal.json'
def private():
    h=sealed()
    assert h['sessions']==[sha(output(i))for i in range(N)]
    return dict(cached=sha(GRADE),games=h['sessions'],driver=sha(ROOT/'src'/'bridge452.py'))
def Yparts(F):
    R=boards()
    s=np.array([[int(R[u][j]['status']['win'])for j in (2,1)]for u in F.ids])
    c=np.array([[int(R[u][j]['status']['commands'])for j in (2,1)]for u in F.ids])
    assert s.shape==c.shape==(len(F.ids),2)
    return s,c
def data(F):
    if not KEY.exists():
        seq=np.random.default_rng(secrets.randbits(128))
        J=seq.integers(0,3,size=(REPS,F.n))
        write(KEY,dict(source=files(),marks=J.tolist(),ids=F.ids))
    rec=read(KEY)
    assert rec['source']==files()and rec['ids']==F.ids
    J=np.array(rec['marks'])
    assert J.shape==(REPS,F.n)and np.isin(J,[0,1,2]).all()
    return J
def history(Y,j):
    n=len(j)
    good=(j!=2)&(Y[np.arange(n),np.minimum(j,1)]==1)
    wins=np.where(good,j,-1)
    marks=np.where(good,-1,j)
    assert (wins<0).sum()+(marks<0).sum()==n
    return wins,marks
def reader(marks):
    def start():
        opened=marks<0
        def cell(i,a,s):
            assert len(a)==len(i)and len(set(i))==len(i)and 1<=len(i)<=BLOCK
            assert not opened[i].any() and np.isin(a,[0,1]).all()and ghash(repr((i.tolist(),a)))==s
            opened[i]=True
            return marks[i].copy()
        return cell
    return start
def simulate(F,real):
    if real:
        J=data(F)
        Y,c=Yparts(F)
    else:
        seq=np.random.default_rng(452)
        J=seq.integers(0,3,size=(3,F.n))
        Y=seq.integers(0,2,size=(F.n,2))
    releases=[];codes=[]
    for r,j in enumerate(J):
        w,m=history(Y,j)
        releases.append(w.tolist())
        codes.append(m.tolist())
    return releases,codes
def key(s):return ghash(repr(s))
def solve(F,s,t):
    result=[]
    for r,(a,b)in enumerate(zip(s,t,strict=True)):
        sol=one(F,r,np.array(a),reader(np.array(b)))
        result.append(sol)
        print('decisions',r,sum(np.array(a)>=0),key(sol),flush=True)
    return result
def run(dry):
    F=features()
    if dry:
        a,b=simulate(F,False)
        x=solve(F,a,b)
        assert solve(F,a,b)==x
        print('simulation complete',len(x))
        return
    assert not HASH.exists()and not ROLL.exists()
    stamp=private()
    s,t=simulate(F,True)
    meta=dict(inputs=files(),source=stamp,coins=sha(KEY))
    write(LOG,dict(**meta,released=s,reserved=t))
    result=solve(F,s,t)
    print('fixed',write(ROLL,dict(attempts=sha(LOG),data=result)),flush=True)
    print('sealed',write(HASH,dict(**meta,attempts=sha(LOG),choices=sha(ROLL))),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    option,=sys.argv[1:]
    assert option in ('check','live')
    run(option=='check')
