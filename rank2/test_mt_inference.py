"""In-memory checks, including independent enumeration of coupled tie priorities."""
import unittest
from types import SimpleNamespace
import itertools
import numpy as np
from rank2.mt_inference import Resampling,average
from rank2.mt_eval import group_weights,normalize
from rank2.mt_assess import measure

class Tests(unittest.TestCase):
    def test_joint(self):
        rng=np.random.default_rng(4)
        groups=['aabcddba','aceefba']
        ds={k:SimpleNamespace(groups=np.array(list(v))) for k,v in enumerate(groups)}
        V=Resampling(ds,101,333)
        mats=[rng.normal(size=(len(v),7)) for v in groups]
        avg=[];draw=[];deletion=[]
        for i,x in enumerate(mats):
            w=group_weights(ds[i].groups)
            if i:w=np.ones(len(x))/len(x)
            avg.append(V.view(ds[i],w).reduce(x))
            idx=np.searchsorted(V.groups,ds[i].groups)
            draw.append(normalize(V.exp[:,idx]*w)@x)
            deletion.append(normalize((V.groups[:,None]!=ds[i].groups[None])*w)@x)
        z=average(avg)
        np.testing.assert_allclose(z.draw,np.mean(draw,0))
        np.testing.assert_allclose(z.deletion,np.mean(deletion,0))
        np.testing.assert_allclose(z.influence.sum(0),0,atol=1.e-12)
    def test_ties(self):
        rng=np.random.default_rng(2)
        n,t,j=8,4,2
        s=rng.integers(2,size=(n,t,j));y=rng.integers(101,size=(n,t))
        d=SimpleNamespace(groups=np.array(list('aaaabcdd')),year='synthetic',lp='toy',unit='esa',
            models=['a','b'],systems=list('1234'),part='assess',scores=s,grade=lambda r:y,fingerprint=lambda:None)
        V=Resampling({0:d},128,55)
        w=group_weights(d.groups)
        state=dict(models=d.models,systems=d.systems,choices=dict(Full=dict(choice=0),Pair=dict(choice=1)),
            system_choice=1,variant='main')
        data,z,x=measure(d,0,w,state,V.view(d,w))
        outcomes=[]
        for perm in itertools.permutations(range(t)):
            p=np.array(perm)
            m=p[s[:,p].argmax(1)]
            a,b=np.take_along_axis(y,m,axis=1).T
            outcomes.append(w@np.stack([a,b,a-b,m[:,0]!=m[:,1],a>b,a<b,abs(a-b)],axis=1))
        fields=['Full','Pair','gain','SystemChange','Improved','Harmed','MeanAbsolute']
        np.testing.assert_allclose(np.mean(outcomes,0),[x[k].value if k!='gain' else data['primary']['value'] for k in fields])

if __name__=='__main__':unittest.main()
