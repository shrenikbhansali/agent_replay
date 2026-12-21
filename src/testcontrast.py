"""Smoke tests for all comparison paths. Fabricated outcomes only."""
from contrastgrade import *
from types import SimpleNamespace as NS
from tempfile import TemporaryDirectory
from pathlib import Path
from contrastpanel import TRAINERS
from versiontests import possibilities
def test(k):
    n=63;b=135
    if k=='372':
        keys=list('DMG')+['blank.blank']+[g+'.'+v for g in 'DM'for v in METHODS if v!='blank']
        def col(g,v):
            if v=='blank':return 'blank.blank'
            if v=='G':return 'G'
            if v=='other':return 'D'if g=='M'else'M'
            return g+'.'+v
        panels={g+'_'+v:[g,col(g,v)]for g in 'DM'for v in list(METHODS)+['G','other']}
    else:
        keys=[v+'.'+q for v in VARS for q in WAYS]
        panels={v+'_'+q:[v+'.'+g for g in q]for v in VARS for q in ('DMX','DMG','DMXG')}
    m=len(keys)
    rng=np.random.default_rng(292)
    ans=rng.integers(0,6,b)
    eq=rng.integers(-1,5,(b,m+1));y=(eq==ans[:,None]).astype(int)
    E=np.repeat(eq[:,None],2,1)
    joint=possibilities(E[:n],y[:n,-1]);checktruth(joint,y[:n,:-1])
    seeds={h:dict(keys=t,choices={z:rng.integers(0,len(t),b).tolist()for z in list(TRAINERS)+['vote','first','last']})for h,t in panels.items()}
    with TemporaryDirectory()as d:
        a=NS(s='s',k=k,d=Path(d),col={h:j for j,h in enumerate(keys)},fx={},stats=[],joint=joint,plan=seeds,n=n,
         ids=range(b),ix=np.arange(b),dev=np.arange(b)>=n,y=y[:,:-1],eq=E[:,:,:-1],charge=np.zeros((b,m,6),int),
         body={x:{i:dict(sql=str(eq[i,j]))for i in range(b)} for j,x in enumerate(keys)})
        names=repair(a)if k=='372'else replication(a)
        assert all(h in a.fx for h in names)
        assert len(a.stats)==len({q['name']for q in a.stats})
        print('tested',k,len(a.fx),len(a.stats))
if __name__=='__main__':test('372');test('3731')
