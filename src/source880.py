"""Seal available public decisions, do not load the assessment key."""
import sqlite3,sys,os,collections,time,itertools,math
import new878 as source
import judge880 as judge
import weights879 as weights
import one846 as wrapper
import serve834 as prior
from serve834 import ROOT,Path,hx,sha,load,put,panel,t,gen,config,src,ARMS
from weights879 import np,METHODS
BASIC=src.basic
VIEWS=BASIC.VIEWS
assert tuple(VIEWS)==tuple('DFRL')
OUT=ROOT/'results/program/880'
def path(m):return OUT/(m+'.json')
def inputpins(m):
    assert m in ('olmo7','olmo1')
    assert load(source.LOCK)['pins']==source.pins()
    assert load(weights.RECORD)['files']==weights.pins()
    g=prior.pins(config(m,'0','B'))
    refs=(Path(__file__),Path(prior.__file__),Path(BASIC.__file__),Path(wrapper.__file__),Path(judge.__file__),
       Path(judge.scorer.__file__),Path(source.__file__),source.PLAN,source.LOCK,
       Path(weights.__file__),weights.PLAN,weights.RECORD)
    for p in refs:g['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    g['public']={q:sha(source.OUT/(q+'.json'))for q in source.NUM}
    return g
def parent(m,u):
    assert u in ARMS
    a=config(m,'0',u)
    p=prior.dest(a)/'checked.json'
    r=load(p);d,meta=prior.origin(a,r['job'])
    assert r['digest']==sha(d/'sealed.json')
    path=prior.prior.path(d,3)
    assert sha(path)==meta['adapters'][3]
    return dict(path=str(path.relative_to(ROOT)),sha=meta['adapters'][3],proof=sha(p),seal=r['digest'])
def rollout(p):
    tasks=source.questions(p)
    msgs={};pairs={};look={}
    for x in tasks:
        k,q=x['key'],x['q']
        assert k not in pairs
        look[k]=[u['key']for u in BASIC.rank(3,q)]
        assert len(set(look[k]))==2 and k not in look[k]
        pairs[k]={}
        for v in VIEWS:
            s=BASIC.message(3,q,v)
            z=hx(s);assert z not in msgs
            msgs[z]=s;pairs[k][v]=z
    assert len(msgs)==4*source.NUM[p] and len(pairs)==len(tasks)
    return msgs,pairs,dict(messages=hx(msgs),views=hx(pairs),archive=hx(look))
def vocab(tr,msgs):
    seq=[gen.prepare(tr,q)for q in msgs.values()]
    lengths=[len(x)for x in seq]
    assert all(0<n<=3790 for n in lengths)
    return dict(cases=len(seq),n=sum(lengths),maximum=max(lengths),digest=hx(seq))
def check(m):
    g=inputpins(m);tr=panel.FixedSize(t.tokenizer(m))
    sources={u:parent(m,u)for u in ARMS};suites={}
    assert len({x['sha']for x in sources.values()})==7
    keys=set()
    for p in source.NUM:
        msgs,pairs,proof=rollout(p)
        assert not set(pairs)&keys
        keys.update(pairs)
        suites[p]=dict(proof=proof,stats=vocab(tr,msgs))
        print('public',m,p,suites[p]['stats'],flush=True)
    roster={k:src.design.assignments(k)for k in ARMS if k!='B'}
    names={source.hx(k):hx(k)for k in BASIC.old.state(3)[0]}
    assert len(names)==len(set(names.values()))==50 and sum(i!=j for i,j in names.items())==1
    cohort=set(load(source.LOCK)['tools'])
    assert len(cohort)==46 and cohort<names.keys()
    supported={names[k]for k in cohort}
    print('assignment keys',len(cohort),len(supported),len(supported&set(roster['X1'])),flush=True)
    group=collections.defaultdict(list)
    for k,x in roster['X1'].items():
        if k in supported:group[x['stage'],x['pair']].append(k)
    eligible=[v for v in group.values()if len(v)==2]
    allkeys=set.union(*(set(q)for q in eligible))
    assert len(allkeys)>=32 and len(keys)==1196
    for k in allkeys:
        for j in '123':assert roster['X'+j][k]['sign']==-roster['Y'+j][k]['sign']
    tr.check()
    assert g==inputpins(m)
    print('verified',len(eligible),len(allkeys),put(path(m),dict(job=os.environ['SLURM_JOB_ID'],sig=g,
           parents=sources,suites=suites,paired=sorted(allkeys),m=m)),flush=True)
def access(m,u):
    record=load(path(m))
    assert record['sig']==inputpins(m)and record['m']==m
    z=record['parents'][u]
    assert z==parent(m,u)
    return record,ROOT/z['path']
def acceptance(cycle,pairs,outputs):
    assert cycle in ('one','two')
    attempts={k:[outputs[z[v]]for v in VIEWS]for k,z in pairs.items()}
    reward=judge.feedback(cycle,attempts)
    answers={};counts=collections.Counter()
    for k,items in attempts.items():
        for p,flag in zip(items,reward[k],strict=True):
            if not flag:continue
            op,args=judge.scorer.parse(p)
            assert op and args is not None
            action=judge.scorer.call(dict(action=op,args=args))
            assert answers.setdefault(k,action)==action
            counts['reformatted']+=int(action!=p['text'])
            counts['strict_difference']+=int(action!=p['text'].strip())
    ledger=dict(total=len(attempts)*4,covered=len(answers),accepted=sum(map(sum,reward.values())),**dict(counts))
    assert responses(reward)==set(answers)
    return reward,answers,ledger
def responses(reward):
    return {k for k,t in reward.items()if sum(t)}
if __name__=='__main__':
    os.umask(0o077)
    for m in sys.argv[1:]:check(m)
