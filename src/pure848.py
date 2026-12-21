"""End-to-end deterministic own-skill, spillover, null and joint fixtures, using valid public dimensions."""
import sqlite3,os,sys
import matrix847 as test
from matrix847 import np,ALL,STATS
def exercise():
    test.tests()
    sig,index=test.patterns()
    data,proof=test.run.identity('olmo7')
    assert proof['sweep']==test.sha(test.sweep.path('olmo7'))
    for i in range(21):
        keys=test.run.names('%02d'%i)
        assert len(set(keys))==4 and all(k[:-1]in ALL for k in keys)
    meta=[dict(api=i,memory=int(j<2),novel=int(j==2 and i%3==0))for i in range(50)for j in range(18)]
    b=np.zeros((42,2,900,4,len(STATS)),dtype=int)
    # J=1 on each focal skill. Add off-diagonal J=1/16 for the next available skill.
    diff=np.zeros((42,900,4),dtype=int)
    for i in range(37):
        for t in ['self','other']:
            j=(i+int(t=='other'))%37
            for k in range(j*18,j*18+(18 if t=='self'else 3)):
                for c in range(4):
                    d=int(c in (1,2));b[i,d,k,c,:5]=1;diff[i,k,c]=1
    # Global effect equals own-only prediction.
    for r in range(3):
        for api in index:
            for u in range(api*18,(api+1)*18):
                for c in range(4):
                    d=int(c in (1,2))^int(sig[r,api]<0)
                    b[37+r,d,u,c,:5]=1;diff[37+r,u,c]=1
    s=test.tables('fixture',b,meta,diff)
    for v in s['effects']:
        if v['metric']!='joint':continue
        if v['contrast']=='own':
            assert v['mean']==1 and v['gt']==v['n']
            assert v['lo']==''or abs(v['lo']-1)<1e-10
        if v['contrast']=='off'and v['group']=='all':assert abs(v['mean']-1/(16*36))<1e-12
        if v['contrast']=='share_largest'and v['group']=='all':assert v['mean']==1
    for v in s['accuracy']:
        if v['rule']=='own':assert v['rmse']==0. and v['agreement']==1.
        if v['rule']=='zero':assert v['rmse']==1. and v['truth']==1.
    assert all(v['changed']==v['correct_shift']==0 for v in s['shams'])
    print('full tables', {k:len(v)for k,v in s.items()})
if __name__=='__main__':exercise()

