"""A simulated perfect interaction, its reversal, two null controls and unequal event frequencies."""
import sqlite3
from measure868 import np,contrasts,aggregate,ALL,CELLS,METRICS,MODES
def run():
    a=np.zeros((5,4));a[1]=[1,0,0,1];a[2]=1-a[1]
    assert contrasts(a)['carry.joint']==1 and contrasts(1-a)['carry.joint']==-1
    assert contrasts(a)['local.joint']==0
    rng=np.random.default_rng(100868)
    z=rng.normal(size=(70,5,1))+rng.normal(size=(70,1,4))
    assert np.allclose(contrasts(z)['carry.joint'],0)
    src={};meta={}
    for i in range(2,9):
        for s in range(1,i+1):
            for d in range(32):
                for k in range(1+(d==0)):
                    rid='1',i,str(s),str(d),str(k)
                    meta[rid]=dict(incoming=int(i==s),novel=int(d>2))
                    x=a.copy()if i==s else 1-a
                    x[0]=int(d==0)
                    src[rid]=np.repeat(x.reshape(-1,1),len(METRICS),axis=1)
    out=aggregate('olmo1','1',src,meta)
    for r in out['paired']:
        c=r['contrast'];g=r['combination']
        if c=='carry.joint':
            assert all(abs(r[u]-int(g=='difference'))<1e-10 for u in ['value','lo','hi'])
        if c=='local.joint':assert abs(r['value'])<1e-10
    for r in out['levels']:
        if r['policy']=='B':assert r['joint']==(0 if r['part']=='novel'else 1/32)
    print('verified synthetic',len(src),len(out['paired']),flush=True)
if __name__=='__main__':run()
