"""Fixtures for the placement cube. Test factorial signs on completely synthetic outcomes."""
from grade470 import *
import tempfile
def test():
    g=lambda den,y:dict(den=[den,den],sql=y,inp=12,out=3)
    t=dict(fired=dict(F={'op':'avg'},N=None,R=None))
    rec=dict(gen={'0':g('A','select q'),'1':g('A','select q'),'2':g('B','select avg(q)'),'F':g('B','select avg(q)')})
    rec['choices']={v:policy(t,rec['gen'],v)for v in WRITES}
    out=outcome(rec,'F',t,[1,'B'],dict(inp=10,out=5,padded=19))
    assert out['S']==out['C']==out['changed']==out['trigger']==out['select']==1 and out['prompt']==0
    rec['gen']['F']['den']=None
    rec['choices']={v:policy(t,rec['gen'],v)for v in WRITES}
    out=outcome(rec,'F',t,[1,'B'],dict(inp=10,out=5,padded=19))
    assert out['S']==out['C']==out['changed']==0 and out['select']==1
    rec['gen']['0']['den']=rec['gen']['1']['den']=None
    rec['choices']={v:policy(t,rec['gen'],v)for v in WRITES}
    assert rec['choices']['F'][1]==-1
    q=np.random.default_rng(470)
    cells={x:q.integers(0,2,(2,27,480)).astype(float)for x in MEASURES}
    X=cells_array(cells)
    for a in FULL:X['S'][a]=6*('F'==a[0])+7*('F'==a[1])+9*(a[1:]=='FF')+5*(a=='FFF')
    f=contrasts(X)
    assert f['R_S_WMH']==f['N_S_WMH']==5 and f['R_S_MH']==11.5
    assert f['R_S_MH_WF']==14 and f['N_S_MH_WN']==9 and f['N_S_W_alone']==6
    with tempfile.TemporaryDirectory() as path:
        summarize(cells,np.repeat(TYPES,40),q.integers(0,28,480),np.arange(480),np.tile(np.arange(40)<24,12),Path(path))
        assert len(list(Path(path).glob('*.csv')))==9
    print('verified selection, failures, factorial signs, summaries')
if __name__=='__main__':test()
