"""Route a request before decoding. Only the rolling example memory and the early inventory are visible."""
import sqlite3,itertools,collections,sys,time,math,os
import arrive628 as choose
from arrive628 import ROOT,Path,hx,sha,load,put,lib,data,cold
OUT=ROOT/'results/program/634'
DOC=ROOT/'notes/634_pre.md'
K=(3,4,8,16,32)
LOCK=OUT/'choices.json'
def sources():
    paths=[Path(__file__),DOC,Path(choose.__file__),Path(data.__file__),Path(lib.__file__),Path(cold.__file__),cold.cur.LOCK]
    return {str(x.relative_to(ROOT)):sha(x)for x in paths}
def known():
    return set(lib.learn(choose.earlier()[0]))
def tokens(text):return data.lexical(text)[0]
def decisions(q,near,memory,old):
    def fresh(z):return z['call'].split(' | ')[0]not in old
    flags=[int(fresh(r))for r in near]
    cnt=sum(flags)
    docs=[collections.Counter(),collections.Counter()]
    sizes=[0,0]
    for r in memory:
        i=int(fresh(r));sizes[i]+=1;docs[i].update(tokens(r['q']))
    assert min(sizes)>0
    # Balanced smoothed word likelihood over observed terms in the request.
    def credit(i):
        return sum(math.log((docs[i][w]+1)/(sizes[i]+2))for w in sorted(tokens(q))if docs[0][w]+docs[1][w]>=2)
    return dict(first=flags[0],any=int(cnt>0),vote=int(cnt>=2),words=int(credit(1)>credit(0)))
def score(k):
    old=known();bank,memory=choose.history(k,'J')
    assert len(old)==4 and old<set(bank)and len(memory)==96
    earlier=choose.history(0,'J')[0]
    locked={}
    for q in choose.public():
        key=q['key'];near=choose.rank(q,memory,'L')
        assert key not in {r['key']for r in memory}
        flags=decisions(q['q'],near,memory,old)
        routes={'original':('000J0',earlier,[]),'full':(choose.name(k,'J','0'),bank,[]),
                'show':(choose.name(k,'J','L'),bank,near),'diverse':(choose.name(k,'J','U'),bank,choose.rank(q,memory,'U'))}
        records={name:dict(tag=tag,prompt=hx(cold.message(q,b,near_)))for name,(tag,b,near_)in routes.items()}
        decisions_={name:dict(full='show'if flag else 'full',retain='show'if flag else 'original')for name,flag in flags.items()}
        locked[key]=dict(gates=flags,chosen=decisions_,routes=records,visible=[r['key']for r in near])
    return dict(choices=locked,inventory=hx(bank),memory=hx(memory),old=hx(earlier))
def verified():
    w=load(LOCK)
    assert w['pins']==sources()
    return w['choices']
def run():
    sig=sources()
    decisions_={str(k):score(k)for k in K}
    assert sig==sources()
    for k,q in decisions_.items():
        print('routed',k,dict(sum([collections.Counter(x['gates'])for x in q['choices'].values()],collections.Counter())))
    print('verified',put(LOCK,dict(job=os.environ['SLURM_JOB_ID'],pins=sig,choices=decisions_)))
    assert verified()==decisions_
if __name__=='__main__':
    os.umask(0o077);run()
