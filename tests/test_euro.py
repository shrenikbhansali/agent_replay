"""End-to-end transcript checks for the four Europarl acquisitions."""
from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import euro_reader as er
import euro_plan as ep
import euro

class Test115(unittest.TestCase):
    def test_policy(self):
        euro.design()
        gen=np.random.default_rng(7701)
        comps=set()
        for k,m in enumerate([0,1,3,6,7,24,32,44,46,72,95,256,999,4000,16012,16667,22555,35551,47500,49999,50000,5,8,11]):
            sid=k//4;band=k%4
            xy=gen.integers(2,size=(3,50000)).astype(bool)
            xy[0]=False;xy[0,gen.permutation(50000)[:m]]=True
            for a in range(4):
                rec=[]
                def observe(phase,new,old):
                    s={}
                    if len(new):s[0]=new,xy[0,new]
                    if len(old):
                        for i in (1,2):s[i]=old,xy[i,old]
                    rec.append(dict(arm=a,phase=phase,signals=s))
                    return xy[0,new],xy[1:,old]
                x=ep.run(sid,band,a,observe)
                y=er.estimate(sid,band,a,rec)
                self.assertEqual(x,y)
                if a==1:comps.add(x['info']['component'])
                if a==3:
                    perm=euro.rows(sid,band)
                    j=int(np.sum((1+xy[0,perm]*2).cumsum()<=50000))
                    self.assertEqual(x['info']['admitted'],j)
                if m==0:self.assertEqual(x['counts'],[0,0])
                if m==50000:self.assertEqual(x['q'],[50000,1])
        self.assertEqual(comps,set(range(4)))

if __name__=='__main__':unittest.main()

