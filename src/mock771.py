"""Known-answer arithmetic tests. No fitted model or grading reference is used."""
import sqlite3,os,sys,itertools,collections
import outcomes765 as services
import anchored770 as tools
from outcomes765 import np
def invocation():
    names=tools.src.old.state(3)[0]
    arms=tools.src.CELLS;rows=[]
    for v in arms:
        signs=tools.src.assignments(v)if v!='B'else {}
        for api in names:
            k=tools.hx(api);meta=tools.src.assignments('X1').get(k,{})
            g=meta.get('pair',-1);mark=signs.get(k,{}).get('sign',0)
            intro=next(j for j in range(4)if api in tools.src.old.state(j)[0])
            for j in range(1+names.index(api)%4):
                for kind,view in itertools.product('PS',(1,-1)):
                    joint=int(view==mark)if kind=='P'else int(view==1)
                    x={c:0 for c in tools.METRICS}
                    x.update(joint=joint)
                    rows.append(dict(m='mock',api=k,arm=v,at=intro,pair=g,sign=mark,focus=view,kind=kind,draw='1',
                            key=(api,j),novel=int(j==0),**x))
    report=tools.reduce_rows('mock','1','PS',rows)
    check=0
    for x in report['effects']:
        if x['contrast']=='D'and x['metric']=='joint':
            assert x['apis']==30
            expected=int(x['kind']!='S')
            assert np.isclose(x['estimate'],expected)
            if x['lo']!='':
                assert np.isclose(float(x['lo']),expected)and np.isclose(float(x['hi']),expected);check+=1
    assert check==3
    print('verified four-tool interaction',check,len(rows),flush=True)
def dialog():
    rows=[];streams=[list(range(8)),list(range(7,-1,-1))]
    for o,order in zip('12',streams,strict=True):
        for i in range(2,9):
            for s in order[:i]:
                new=s==order[i-1]
                for d in range(32):
                    for q in range(2+int(d==0)):
                        for v,(t,w)in itertools.product('MLBP',services.CONDITIONS):
                            value=float(new and t=='before'and w=='L'and v=='B'or v=='L'and w=='L'and t=='after')
                            # Two deliberately sparse partitions. Call weight within a dialogue must change.
                            data=dict.fromkeys(services.METRICS,0)
                            data.update(joint=value,inputs=1.+int(d==0),method=int(q==0),new_payload=int(d%4>0),new_value=int(d==2))
                            rows.append(dict(order=o,release=i,service=s,dialogue=(s,d),decision=(s,d,q),incoming=int(new),
                                          policy=v,phase=t,view=w,**data))
    tables=services.aggregate('mock','12','MLBP',rows)
    for r in tables['levels']:
        if r['part']=='all':
            assert abs(r['inputs']-(1+1/32))<1e-9
            assert abs(r['method']-(31/64+1/96))<1e-9
    focus={r['contrast']:r for r in tables['effects']if r['order']=='pool'and r['part']=='all'and r['panel']=='incoming'}
    for k in ('B.withdraw','L-P.post'):
        assert np.allclose([focus[k][j]for j in ('value','lo','hi')],1)
    q=next(x for x in tables['changes']if x['contrast']=='B.withdraw'and x['part']=='all'and x['order']=='pool')
    assert np.isclose(q['value'],1)and q['valid_draws']==10000
    q=next(x for x in tables['changes']if x['contrast']=='B.withdraw'and x['part']=='value'and x['order']=='pool')
    assert np.isclose(q['value'],1)and q['lo']==''and q['valid_draws']<9000
    assert sum(r['count']for r in tables['cross']if r['part']=='all'and r['panel']=='mixed')==len(rows)//4
    print('verified dialogue weighting and missing strata',len(rows),flush=True)
if __name__=='__main__':invocation();dialog()
