"""End-to-end transcript checks for the five News Commentary acquisitions."""
from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import news_reader as er
import news_plan as ep
import news

class Test117(unittest.TestCase):
    def test_policy(self):
        news.design()
        gen=np.random.default_rng(7701)
        comps=set()
        for k,m in enumerate([0,1,3,6,7,24,32,44,46,72,95,256,999,4000,16012,16667,22555,35551,47500,49999,50000,5,8,11]):
            sid=k//4;band=k%4
            xy=gen.integers(2,size=(3,50000)).astype(bool)
            xy[0]=False;xy[0,gen.permutation(50000)[:m]]=True
            for a in range(5):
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
                if a==2:self.assertEqual((x["cost"],x["rounds"]),(50000,4))
                if a==1:comps.add(x['info']['component'])
                if a==3:
                    perm=news.rows(sid,band)
                    j=int(np.sum((1+xy[0,perm]*2).cumsum()<=50000))
                    self.assertEqual(x['info']['admitted'],j)
                if m==0:self.assertEqual(x['counts'],[0,0])
                if m==50000:self.assertEqual(x['q'],[50000,1])
        self.assertGreaterEqual(len(comps),2)
        for sid in range(6):
            for k in range(4):
                self.assertEqual(sorted(news.sequence(sid,k)),list(range(5)))
                np.testing.assert_array_equal(news.rows(sid,k),news.rows(sid,0))

if __name__=='__main__':unittest.main()

