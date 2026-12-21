"""360. Extract only approved and result-equivalent scripts for teaching."""
from school import ROOT,DEST,HOME,sha,read,write,hashed,corpus,sources,loc
import sys,collections
WH=DEST/'options360'
def make():
    from querystats import rows,raw
    m='7';w=4
    logs=rows(m,w,('main',))['B']
    v,x,o=raw(m,w)
    approved=corpus(m,w,'Ball')
    k=0;result=[];hist=collections.Counter();distinct=set()
    for u,j,y in zip(v['stream'],logs['stream'],logs['bits']):
        if not y:continue
        uid,prefix,submitted=approved[k]
        assert u==uid and j>=0;k+=1
        actions=v['work'][u]['actions']
        assert x[actions[j]]['sql']==submitted
        eq=o[u]['group'][0]
        assert eq[j]>=0
        pool=[submitted]
        for idx,label in enumerate(eq):
            if label!=eq[j]:continue
            sql=x[actions[idx]]['sql']
            assert sql and o[u]['meta'][idx][0]=='ok'
            if sql not in pool:pool.append(sql)
        result.append([u,prefix,pool]);hist[len(pool)]+=1
        for t in pool:distinct.add((u,t))
    assert k==len(approved)==3016 and len(distinct)==6450
    return result
def tools():return sources()+[ROOT/'src'/'witness.py',ROOT/'notes'/'360_witness_pre.md']
def create():
    rows=make()
    dst=WH/'bank.json'
    assert not dst.exists()
    key=write(dst,dict(src={q.name:sha(q)for q in tools()},archive=sha(loc(7,4,'Ball')),rows=rows))
    print('bank',key,collections.Counter(len(q[-1])for q in rows),flush=True)
def bank():
    d=read(WH/'bank.json')
    assert d['src']=={q.name:sha(q)for q in tools()}and d['archive']==sha(loc(7,4,'Ball'))
    return d['rows']
def flatten(rows):return [[u,x,y]for u,x,Y in rows for y in Y]
if __name__=='__main__':create()
