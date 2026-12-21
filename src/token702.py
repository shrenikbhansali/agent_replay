"""Check chat boundaries and compressed cost for every public request in the tool-adaptation stream."""
import sqlite3,sys,os,collections,functools
import pack702 as p
from pack702 import release,ROOT,Path,sha,hx,put,load
def check(m):
    assert load(release.LOCK)['pins']==release.pins()
    t=p.tokenize(m)
    labels=t(list(p.LABELS),add_special_tokens=False).input_ids
    assert list(map(len,labels))==[1,1]
    print(m,labels,flush=True)
    rows=[];keys=set()
    for d in release.DS:
        for j in range(1,len(release.PLAN[d][0])+1):
            mq=release.get(d,0,j,'menu')
            qs=sum([release.get(d,f,j,'public')for f in range(2)],[])
            assert len(qs)==release.PLAN[d][0][j-1]
            for q in qs:
                assert q['key']not in keys
                keys.add(q['key'])
                for s in range(j,len(release.PLAN[d][0])+1):
                    bank=release.get(d,0,s,'menu')
                    for view,choices in ((bank,bank),(bank,mq),(mq,bank),([],mq),([],bank)):
                        item=p.prepare(t,q['q'],view,choices,check=s==j and bool(view))
                        rows.append(dict(d=d,s=s,j=j,k=q['key'],v=len(view),digest=hx(item),**p.costs(item)))
    assert len(keys)==194
    t.check()
    print(m,len(rows),{f:max(x[f]for x in rows)for f in ('prefix','maximum','maxlogical','calls')},flush=True)
    return dict(m=m,labels=labels,items=hx(rows),n=len(rows),cases=len(keys))
if __name__=='__main__':
    os.umask(0o077)
    proof={m:check(m)for m in ('olmo1','olmo7')}
    print('completed',put(p.OUT/'encoded.json',dict(proof=proof,job=os.environ['SLURM_JOB_ID'],lock=sha(release.LOCK),
                      code=sha(Path(__file__)),packed=sha(Path(p.__file__)))))

