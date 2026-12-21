"""Timing trial protocols. All estimator decisions use charged grades only."""
from release import *
import four_round as fast

PLAN=ROOT/'notes/92_timing_pre.md'
SEQUENCE=('uniform','quota','original','insertion')
ORDER=(0,1,3,2)
SOURCE=(*CODE,'four_round.py','time_rules.py','time_worker.py')


def validate_code():
    decisions()
    assert digest(SETUP)==load(COMMIT)['setup']
    for line in PLAN.read_text().splitlines():
        words=line.split()
        if len(words)==2 and len(words[0])==64:
            assert digest(ROOT/words[1])==words[0]
    for f,sig in load(SETUP)['code'].items():
        assert digest(ROOT/'src'/f)==sig
    return key('|'.join([digest(PLAN),*(digest(ROOT/'src'/f) for f in SOURCE)]))


def name(sid,b):
    return f'time92_{sid}_{b}'


def sequence(sid,branch):
    task=STREAMS[sid][0]
    return tuple(SEQUENCE[(i+2*task+branch)%4] for i in ORDER)


def family(sid,branch):
    return ('h100','h200')[(sid//2+branch)%2]


def run(sid,branch,method,ask):
    """ask(wave, phase, slots, ids) returns (len(slots),len(ids)) binary errors."""
    rng=np.random.default_rng([920013,sid,branch])
    prev=[2,3]
    if method=='uniform':
        ids=rng.permutation(N)[:N//3]
        y,a,d=ask(1,'uniform',[branch,*prev],ids)
        estimate=(y&~np.stack([a,d])).mean(axis=1)
        return dict(rounds=1,cost=3*len(ids),estimate=estimate.tolist())
    if method=='quota':
        order=rng.permutation(N)
        remaining=N;accepted=screened=waves=0
        need=[]
        while remaining:
            take=min(N-accepted,max(1,remaining//3))
            ids=order[accepted:accepted+take]
            assert len(ids)>0
            waves+=1
            y,=ask(waves,'prefix',[branch],ids)
            screened+=take
            cost=take+2*int(y.sum())
            if cost>remaining:
                assert take==1 and y[0]
                break
            need.extend(ids[y])
            accepted+=take;remaining-=cost
        estimate=np.zeros(2)
        if len(need):
            waves+=1
            x=ask(waves,'verify',prev,np.asarray(need,dtype=np.int64))
            estimate=(~x).sum(1)/accepted
        assert screened-accepted in (0,1)
        return dict(rounds=waves,cost=screened+2*len(need),estimate=estimate.tolist(),
                    accepted=accepted,hits=len(need),screened=screened)
    assert method in ('original','insertion')
    gen=(pf if method=='original' else fast).requests(rng,2)
    req=next(gen)
    wave=0
    while True:
        wave+=1
        if len(req.current):r=ask(wave,req.phase,[branch],req.current)[0]
        else:r=ask(wave,req.phase,prev,req.previous)
        try:req=gen.send(r)
        except StopIteration as end:
            result=end.value
            assert result.rounds==wave and result.cost<=N
            estimate=result.fraction if method=='original' else result.fractions
            return dict(rounds=wave,cost=result.cost,estimate=estimate.tolist())
