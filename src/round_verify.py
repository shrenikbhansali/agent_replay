"""Rescore all exported small-game policies and adversarial priors."""
import numpy as np
import round_game as game
import stats_io as io
import sys


def verify(path):
    data,=io.csv_rows(path); stored=path.with_suffix('.npz')
    assert data['digest']==io.digest(stored)
    n,w,b=map(int,[data['n'],data['W'],data['b']])
    g=game.Game(n,b,w)
    with np.load(stored) as z:
        np.testing.assert_array_equal(z['states'],[(a,*s) for a,s in g.states])
        np.testing.assert_array_equal(z['tables'],g.tables)
        np.testing.assert_array_equal(z['actions'],g.choices)
        np.testing.assert_array_equal(z['owner'],g.owner)
        np.testing.assert_allclose(g.interior@z['opt'],1.,atol=4.e-14,rtol=1.e-14)
        assert min(z['opt'])>=0 and min(z['prior'])>=0
        assert abs(sum(z['prior'])-1)<1.e-13
        v,_,_=g.bayes(z['prior'])
        upper,_,_=g.reconstruct(z['opt'],z['est'])
        np.testing.assert_allclose(z['risk'],upper,rtol=1.e-11,atol=5.e-12)
        nnz=sum(z['prior']>1.e-5)
    hi=max(upper)
    assert abs(v-float(data['lower']))<1.e-10 and abs(hi-float(data['upper']))<1.e-10
    assert hi>=v-1.e-11
    return dict(n=n,W=w,b=b,upper=hi,lower=v,gap=hi-v,source=path.name,status=data['status'],
                support=nnz,actions=g.J,states=g.I,tables=len(g.tables),terminal=g.L)


def main():
    rows=[verify(p) for p in sorted((io.RES/'rounds').glob('game_*.csv'))]
    for k,block in io.group(rows,['n','W']).items():
        z=sorted(block,key=lambda x:x['b'])
        if z[0]['b']==1:assert z[0]['upper']>=k[0]/12
        for i,j in zip(z,z[1:]):
            assert j['lower']<=i['upper']+1e-11
            j['prev']=i['b'];j['gapmin']=i['lower']-j['upper'];j['gapmax']=i['upper']-j['lower']
    print('Count, max abs and max rel gap',len(rows),max(r['gap'] for r in rows),max(r['gap']/r['lower'] for r in rows))
    io.write('rounds/game.csv',rows)


if __name__=='__main__':main()
