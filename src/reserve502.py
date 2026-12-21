"""Reusable guard for pilots involving ScienceWorld or AgentBoard BabyAI."""
from env502 import OUT,Path,sha,pins,source,os,put,sys,json,hx
from recheck502 import unpack
from map502 import ordered
import tempfile
RES=OUT/'pilot.json'
def inspect():
    grid=json.loads((OUT/'baby.json').read_text());science=json.loads((OUT/'science.json').read_text())
    assert grid['files']==science['files']==pins()and not science['errors']
    assert grid['union']==76 and grid['overlap']==20
    mask={};held={};allowed={}
    for t,d in sorted(science['variations'].items()):
        train,dev,test=map(lambda k:set(d[k]),('train','dev','test'))
        assert not (train&dev or train&test or dev&test)
        mask[t]=set(int(k.split(':')[1])for k,x in science['pairs'].items()if k.split(':')[0]==t)
        assert mask[t] <= train|dev|test
        allowed[t]=sorted(train-mask[t])
        held[t]=sorted(mask[t])
    assert sum(map(len,allowed.values()))==1286
    # The published streams occupy the same four seeds per evaluated family.
    # Reserve all four even in families outside the supplied streams.
    _,grid_levels=ordered()
    reserved={t:list(range(1234,1238))for t in grid_levels.values()}
    pairs={}
    for subset in ('conventional','dependent'):
        entries=source('agentboard_babyai',subset)
        pairs[subset]=[(x['additional_info']['subtask'],1234+x['occurrence_index'])for x in entries]
        assert all(s in reserved[g] for g,s in pairs[subset])
    combined=set(pairs['conventional']+pairs['dependent'])
    assert len(combined)==76
    p=OUT/'baby.json';q=OUT/'science.json'
    return dict(sources={k.name:sha(k)for k in (Path(__file__),p,q,OUT/'grid.json')},science=allowed,withheld=held,
         levels=grid_levels,seeds=reserved,complementary=sorted((t,s)for t,v in reserved.items()for s in v if (t,s)not in combined))
def pilot():
    d=json.loads(RES.read_text())
    assert all(sha(Path(__file__) if k.endswith('.py') else OUT/k)==h for k,h in d['sources'].items())
    return d
def check(d,env,t,s):
    assert isinstance(s,int)
    if env=='science':assert s in d['science'][t],(env,t,s)
    elif env=='baby':assert t in d['seeds']and s>=0 and s not in d['seeds'][t],(env,t,s)
    else:raise ValueError(env)
def verify(d):
    def reject(*v):
        try:check(d,*v)
        except AssertionError:return
        raise AssertionError(v)
    n=0
    for t,vs in d['withheld'].items():
        for v in vs:reject('science',t,v);n+=1
        for v in d['science'][t]:check(d,'science',t,v)
    for t,vs in d['seeds'].items():
        for v in vs:reject('baby',t,v);n+=1
        check(d,'baby',t,5001)
    assert n==202 and len(d['complementary'])==36
    print('rejected',n,'available science',sum(map(len,d['science'].values())))
if __name__=='__main__':
    os.umask(0o077)
    with tempfile.TemporaryDirectory()as loc:
        unpack(loc);doc=inspect()
        verify(doc)
        print(put(RES,doc));verify(pilot())
