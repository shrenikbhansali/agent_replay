"""A synthetic perfect effect, a null and retention noise on the already graded 801 group structure."""
import sqlite3,itertools,collections,csv
import index814 as s
from index814 import np
def test():
    with (s.ref.hits801.OUT/'cases.csv').open()as f:
        cases=[x for x in csv.DictReader(f)if int(x['checkpoint'])==4]
    assert len(cases)==800
    rows=[]
    for bank in s.PAIRS:
        assignment=s.plan.design.assignments(bank)
        for q in cases:
            api=q['api'];j=int(q['source'])-1
            old=api in assignment
            group='incoming'if j==3 else'paired'if old else'unpaired'
            cluster='p%d_%d'%(j,assignment[api]['pair'])if old else('u'if j<3 else'i'+api)
            keep=int(not old or assignment[api]['sign']==1)
            assert keep+int(not old or s.plan.design.assignments(s.source('reverse',bank))[api]['sign']==1)==1+int(not old)
            rows.append(dict(group=group,api=api,cluster=cluster,start=j+1,key=q['key'],bank=bank,inside=keep,
                        novel=int(q['repeat']==q['empty']=='0'),E_read=keep,E_hit=keep))
    raw=np.zeros((4800,len(s.CONDS),len(s.FIELDS)))
    assert s.FIELDS[0]=='joint'
    for i,q in enumerate(rows):
        k=q['inside']
        choice={v:{'show':k}for v in s.RULES}
        for j,v in enumerate(s.CONDS):
            p,w=v.split('.');read=s.deployment(w,choice)
            raw[i,j,s.FIELDS.index('read')]=int(read!='D')
            if p not in ('aligned','reverse'):continue
            # A skill is prepared for one mode. Unpaired skills do not respond to the assignment.
            hit=(p=='aligned')==bool(k)
            raw[i,j,0]=int((read!='D')==hit)if q['group']=='paired'else 0
    ans=s.report('dummy',rows,raw)
    a={(v['group'],v['contrast']):v for v in ans['effects']if v['metric']=='joint'}
    for k,u in [('all',.72),('paired',1),('paired_supported',1),('paired_unsupported',1),('incoming',0),('unpaired',0)]:
        z=a[k,'alignment.GE']
        assert abs(z['value']-u)<1e-10
        if k!='unpaired':assert max(abs(z[h]-u)for h in ('lo','hi'))<1e-10
    assert a['all','alignment.RE']['value']==0 and a['all','alignment.D']['value']==0
    assert len(ans['api'])==300*len(s.CONDS)
    print('passed',len(a),len(ans['plans']),len(ans['api']))
if __name__=='__main__':test()
