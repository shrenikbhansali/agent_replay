"""Known success in four combinations, an additive outcome, null and reversed arms."""
import sqlite3
import stats859 as est
from stats859 import ARMS,FORMS,FIELDS,np,paired
def fixture(m):
    t={}
    for release in range(2,7):
        for j in range(84*release):
            slot=t[('1',release,str(j))]={}
            g=int(j>=84*(release-1))
            for arm in ARMS:
                X,v=arm
                sign={'B':0,'X':1,'Y':-1,'P':-1,'Q':1}[X]
                r=slot[arm]=dict(order='1',release=release,goal=str(j),model=m,case=str(j),
                   room=j%55,incoming=g,taught=j%2,stored=0,family=j//84,arrival=1+j//84,arm=arm)
                for h in paired.VIEWS:
                    b=1 if h=='R'else -1;a=1 if v=='L'else -1
                    z=int(a*b==sign*(1 if g else -1))
                    for f in FIELDS:r[h+'_'+f]=0
                    r[h+'_inputs']=200+20*b+(a if m[0]=='A'else 0)
                    r[h+'_win']=z;r[h+'_routine']=1-z
                    r[h+'_item']=int((a==sign)if sign else b>0)
                    r[h+'_place']=int(b==sign)
                    r[h+'_joint']=g*z
    return t
for m in ['A7','O1']:
    out=est.analyze(m,'1',fixture(m))
    for z in out['paired']:
        v={'win':1,'routine':-1,'item':0,'place':0,'joint':.5}.get(z['metric'],0)
        if z['comparison']=='one':v=-v
        assert abs(z['value']-v)<1e-10,(v,z)
        if z['level']=='means':
            assert abs(z['lo']-v)<1e-10 and abs(z['hi']-v)<1e-10
    assert len(out['paired'])==2*len(paired.TARGETS)*7
    print(m,'checked',len(out['paired']),len(out['orientation']))
print('all planted checks passed')
