"""Private marks. Only successful episodes of the frozen object density policy become public."""
from house454 import *
from execute437 import boards,sealed,AREA,output,N
import secrets
PRIVATE=AREA.parent/'student454'
KEY=PRIVATE/'allocation.json'
HASH=PRIVATE/'teacher.json'
def signature():
    m=sealed()
    assert m['sessions']==[sha(output(i))for i in range(N)]
    return dict(pins=pins(),potential=m['sessions'],version=sha(ROOT/'src'/'execute437.py'))
def marks():
    q,_=bootstrap()
    if not KEY.exists():
        matrix={str(k):[secrets.randbelow(3)for u in q['trial']]for k in TRIALS}
        write(KEY,dict(mark=matrix,ids=q['trial'],sig=signature()))
    value=read(KEY)
    assert value['ids']==q['trial']and value['sig']==signature()
    m=value['mark']
    assert list(m)==list(map(str,TRIALS))and np.isin(list(m.values()),[0,1,2]).all()
    assert all(len(m[k])==len(q['trial'])for k in m)
    return q,m
def freeze():
    return dict(code=signature(),public={str(k):sha(release(k))for k in TRIALS},allocation=sha(KEY))
def run():
    assert not HASH.exists()
    q,m=marks();A=boards()
    for k in TRIALS:
        wins={u:A[u][2]for u,j in zip(q['trial'],m[str(k)],strict=True)if j==0 and A[u][2]['status']['win']}
        assert all(v['agent']=='dense'for v in wins.values())
        print('approved',k,len(wins),write(release(k),dict(wins=wins,k=k,pins=pins())),flush=True)
        check(k)
    print('sealed',write(HASH,freeze()),flush=True)
if __name__=='__main__':
    os.umask(0o077);run()
