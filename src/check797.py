"""Duplicate control outcomes for the new contrast. Test zero interaction and recover 780 uncertainty."""
import sqlite3,os,sys,csv,collections,math
from estim797 import plans,prior,readout
def run(m):
    old,cases,names,levels=prior.gather(m,'base')
    names=['O'+k if len(k)==2 else k for k in names]
    for k,t in cases.items():cases[k]={'O'+v if len(v)==2 else v:y for v,y in t.items()}
    for f,p,views in plans('all'):
        for v in views:
            name=f+p+v;names.append(name)
            for k,table in cases.items():
                val=table['O'+p+('R'if v in 'RP'else'N')]
                table[name]=dict(val,first_varied=table['ONR']['first_move'],numbers=0,texts=val['legal'],
                     ones=val['top'],first_code='D',first_no=val['first_top'])
    assert len(names)==34
    tables=readout(m,cases,names,levels)
    assert len(tables['data'])==896*24
    old={(r['group'],r['metric']):r for r in csv.DictReader((prior.OUT/m/'base'/'effects.csv').open())if r['contrast']=='R-N.interaction'}
    matched=0;nulls=0;maxdiff=0.
    for z in tables['effects']:
        if z['contrast']in ('I-D.deploy','I-D.position','D-O.deploy','I-D.code','I.joint','I.code','D.code'):
            err=max(abs(z[k])for k in ('value','lo','hi'))
            maxdiff=max(maxdiff,err)
            assert err<(1e-9 if z['metric']=='tokens'else 1e-13),z
            nulls+=1
        if z['contrast']in ('I.deploy','D.deploy','D.position','O.deploy')and z['metric']in prior.TESTS:
            w=old[z['group'],z['metric']]
            for k in ('value','lo','hi'):
                assert abs(z[k]-float(w['estimate'if k=='value'else k]))<1e-10
            matched+=1
    assert matched and nulls
    print('checks',m,matched,nulls,len(tables['data']),'maximum absolute residual',maxdiff)
if __name__=='__main__':run('olmo7')
