"""Validate on already graded 752 responses, without importing any new outcomes."""
import sqlite3,sys,time,os
import mark786 as grade
from mark786 import paths,source,ref,prev,fit,hx,load,lib,ARMS,prior,sheet,ROOT
def test(m,s):
    tic=time.monotonic();a=ref.config(m,s)
    previous,meta,receipt=source.access(a)
    _,desc=lib.audit.enrolled()
    arrived={x['case']:j for j in range(6)for x in prev.public(s,j)[32:]}
    labels={(r['release'],r['case']):r for r in sheet(ROOT/'results/program/755'/m/s/'cases.csv')
             if r['variant']=='VX'and r['state']=='after'}
    assert len(labels)==1680
    assert m=='olmo7'
    lines={v:{str(i):previous[source.slot(i,'after')]for i in range(1,6)}for v in ARMS}
    print('pins',hx(grade.pins(m,s)),flush=True)
    for k in '12345':
        i=int(k);obj,cache,fp=paths.history(s,'123'if i<=3 else'45')
        slots,trials,idx=paths.action_table(s,k,lines)
        assert set(slots)<=set(cache)and all(obj['batch'][k][u]==v for u,v in slots.items())
        check=dict(lines=lines,plans={k:trials},slots=slots,outcomes=cache)
        rows,repeat=grade.process(m,s,k,check,previous,desc,arrived)
        assert len(repeat)==2*(i+1)*84 and all(x['same']for x in repeat)
        for r in rows:
            x=labels[str(r['release']),r['case']]
            for key,v in r.items():
                if key not in ('model','arm','arrival','D_limit','R_limit'):
                    assert x[key]==str(v),(key,v,x[key])
        print('confirmed',s,i,len(rows),len(slots),round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':test(*sys.argv[1:])
