"""Unambiguous toy distributions for the instance-level selectors, verified separately before consuming choices."""
import sqlite3
from confident871 import pick,probability,check_single,np,RULES
def near(x):
    p=np.full(50,1e-9)
    p[:len(x)]=x
    return np.log(p/p.sum())
def main():
    uniform=near(np.ones(50));pure=near([.99,.01])
    first=near([.6,.2,.2]);second=near([.575,.425])
    z=np.stack([np.stack([first,second,pure,uniform,uniform]),np.stack([second,first,uniform,pure,uniform])])
    y=np.stack([np.stack([uniform]*103)]*2)
    x=np.stack([z,z[::-1]]).astype(np.float32)
    aux=np.stack([y,y[::-1]])
    p,stats=pick(x,aux)
    check_single(x,aux,p)
    # Entropy and probability disagree on the first query. Probability and margin agree here.
    for k in ('entropy','cc','practice'):assert list(p[k][0])==[1,-1,-1,1,1]
    for k in ('maximum','raw','gap'):assert list(p[k][0])==[-1,1,-1,1,1]
    for k in RULES:
        assert np.array_equal(p[k][0,:4],-p[k][1,:4])
        assert p[k][0,-1]==p[k][1,-1]==1
    x[:,1]-=12
    r,_=pick(x,aux)
    assert (r['raw']==-1).all()
    rng=np.random.default_rng(12871)
    for n in (3,17,1169):
        data=rng.normal(size=(3,2,n,50))
        prior=rng.normal(size=(3,2,103,50))
        u,v=pick(data-10,prior-10);check_single(data-10,prior-10,u)
        alt,_=pick(data[...,::-1]-10,prior[...,::-1]-10)
        assert all(np.array_equal(u[k],alt[k])for k in RULES)
    print('verified synthetic instance choices',RULES)
if __name__=='__main__':main()
