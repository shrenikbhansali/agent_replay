"""Prospective instruction-only versus delegation-aware adapter forecasts. No model or transfer results."""
import sqlite3,os,time,math,collections,itertools,sys
import lesson582 as lesson
from lesson582 import ROOT,Path,sha,hx,put,load,board,frame,grid,core,deploy,panel,t,json,interface,BUNDLES
from lesson582 import c,flow,src
OUT=ROOT/'results/program/587'
DOC=ROOT/'notes/587_pre.md'
RECEIPT=OUT/'sealed.json'
HM=tuple(h+m for h,m in itertools.product(lesson.STATES,repeat=2))
def pins():
    paths=[DOC,Path(__file__),lesson.LOCK,Path(lesson.__file__),Path(deploy.__file__),Path(flow.__file__),
           Path(deploy.grow.__file__),Path(deploy.memory.__file__)]
    return dict(source=lesson.pins(),files={str(p.resolve().relative_to(ROOT)):sha(p)for p in paths})
def representation(q):
    terms=c.words(q)
    return set(terms)|set(zip(terms,terms[1:]))
def kernel(p,q):
    assert p and q
    return math.exp(4*len(p&q)/math.sqrt(len(p)*len(q)))
def prepare(doc,pack,u):
    keys=lesson.keys(doc,u)
    lists={v:lesson.released(doc,pack,u,v)[0]for v in lesson.STATES}
    lookup={v:set(flow.index(items)) for v,items in lists.items()}
    assert not lookup['0'] and set(map(hx,keys['test'])).isdisjoint(lookup['D']|lookup['C'])
    scores=[]
    for uid in sorted(lookup['D']|lookup['C']):
        sign=int(uid in lookup['D'])-int(uid in lookup['C'])
        g=pack[str(u)]['public'][uid];assert g['approved']
        other={v:[z for z in histories if z['case']!=uid] for v,histories in lists.items()}
        assert all(uid not in flow.index(z)for z in other.values())
        rules={v:c.programs(c.samples('grid',bank),len(bank))for v,bank in other.items()}
        memory={v:deploy.Query('grid',bank)for v,bank in other.items()if bank}
        counts=dict.fromkeys(HM,0);past=[]
        for x in g['steps']:
            desc=c.describe('grid',g['goal'],x['obs'],x['menu'],past)
            assert x['legal'] and x['cmd']in desc[2]
            auto={v:c.propose(r,desc)is not None for v,r in rules.items()}
            case={'0':False}
            for v,m in memory.items():
                d=deploy.grow.extend(m,g['goal'],x['obs'],past,desc)
                case[v]='case/both/8'in d[1]
                assert all(other[v][m.rows[i][0]]['case']!=uid for i in m.neighbors)
            for h,z in HM:counts[h+z]+=int(not auto[h]and not case[z])
            past.append(dict(obs=x['obs'],menu=x['menu'],cmd=x['cmd']))
        assert counts['00']==len(past)>0
        assert all(0<=counts[h+m]<=min(counts[h+'0'],counts['0'+m])for h,m in HM)
        scores.append(dict(case=uid,sign=sign,goal=g['goal'],remaining=counts))
    assert len(scores)+len(lookup['D']&lookup['C'])==len(lists['D'])+len(lists['C'])
    return scores
def predict(q,old):
    vector=representation(q);w=[kernel(representation(z['goal']),vector)for z in old]
    total=math.fsum(w)
    ans={}
    for v in HM:
        est=math.fsum(a*z['sign']*(z['remaining'][v]/z['remaining']['00']) for a,z in zip(w,old))/total
        ans[v]=dict(score=est,choice='D'if est>=0 else'C')
    return ans
def targets(doc,pack,u):
    keys=lesson.keys(doc,u)
    history={k:{x['goal']for x in [pack[str(u)]['public'][hx(z)]for z in keys[k]]}for k in 'DC'}
    return keys,history
def origin():
    q=load(RECEIPT)
    assert q['pins']==pins()and sha(OUT/'predictions.json')==q['predictions']and sha(OUT/'availability.json')==q['availability']
    return load(OUT/'predictions.json')
def run():
    tic=time.monotonic()
    with interface.session():
        sig=pins()
        doc,pack=lesson.access()
        availability={};forecasts={};switches=collections.Counter();memo={}
        with grid.world()as (guard,cls):
            for u in BUNDLES:
                old=availability[str(u)]=prepare(doc,pack,u)
                keys,history=targets(doc,pack,u)
                for ix,k in enumerate(keys['test']):
                    env=board.Board(k,guard,cls)
                    try:
                        board.authorize(env,doc)
                        q=env.goal
                        ident=hx(k)
                        assert ident not in forecasts and env.calls==0 and env.native==0
                        calls=predict(q,old)
                        assert memo.setdefault((u,q),calls)==calls
                        forecasts[ident]=dict(bundle=u,population='target'if ix<28 else'other',mission=hx(q),values=calls,
                                             matched=[v for v in 'DC'if q in history[v]])
                        switches.update({k:int(calls[k]['choice']!=calls['00']['choice']) for k in HM})
                    finally:env.close()
                print('verified',u,len(old),len(forecasts),round(time.monotonic()-tic,2),flush=True)
        assert len(forecasts)==512 and not switches['00']and pins()==sig
        OUT.mkdir(parents=True,exist_ok=False)
        print('done',put(RECEIPT,dict(job=os.environ['SLURM_JOB_ID'],pins=sig,predictions=put(OUT/'predictions.json',forecasts),
               availability=put(OUT/'availability.json',availability),switches=switches,seconds=time.monotonic()-tic)),switches)
        assert origin()==forecasts
if __name__=='__main__':
    os.umask(0o077);run()
