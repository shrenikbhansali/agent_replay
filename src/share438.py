"""Share one revision across all calls or specialize the same two revisions by call slot."""
from contrastpanel import ROOT,sha,write,read,panel,fit,deploy,NS
from rep373 import OUT
import numpy as np
import itertools,sys
ARCHS=('DMX','DMG','MCE','DAB')
TAGS=[''.join(a)for a in itertools.product('DM',repeat=3)]
COINS=dict(shared=('DDD','MMM'),first=('DMM','MDD'),second=('DMD','MDM'),third=('DDM','MMD'),
           varied=tuple(TAGS[1:-1]))
HERE=OUT/'mix438'
def seeds(s):
    assert s in ('1','7','13')
    return [4131,4132,4133]if s=='13'else[3731,3732,3733]
def root(s,k):return HERE/f'{s}_{k}.json'
def code():
    return {p.name:sha(p)for p in [*[ROOT/'src'/(k+'.py')for k in
        ('share438','contrastpanel','retune','versiontests','querybasis','graph_tasks','panelverify')],
        ROOT/'notes'/'438_marginal_pre.md']}
def setup(s,k):
    assert k in seeds(s)
    if s=='13':
        import panel413
        a=panel413.setup(s,k)
    elif k==3731:
        import laterpanel
        a=laterpanel.setup(s,'380')
    else:
        import morepanel
        a=morepanel.setup(s,k)
    pub=read(a.record);p=read(a.choice)
    assert p['data']==sha(a.record)and p['inputs']==pub['inputs']==a.inputs
    assert pub['keys']==a.keys and len(pub['probe'])==1436 and len(pub['dev'])==1244
    a.panels={g+'_'+tag:[v+'.'+h for v,h in zip(tag,g)]for g in ARCHS for tag in TAGS}
    a.proof=dict(record=sha(a.record),parent=sha(a.choice),code=code(),s=s,k=k)
    return a,pub,p['panels']
def run(s,k):
    a,pub,prior=setup(s,k)
    result={}
    for label,keys in a.panels.items():
        b=panel(a,pub,label)
        rules={'set':fit(b,'set'),'vote':dict(rule='vote012'),'first':dict(rule='first012')}
        choice={mode:deploy(b,mode,w).tolist()for mode,w in rules.items()}
        assert all(len(t)==2680 for t in choice.values())
        arch,v=label.split('_')
        if len(set(v))==1:
            old=prior[v[0]+'_'+arch]
            assert keys==old['keys']and all(old['choices'][mode]==t for mode,t in choice.items())
            assert np.allclose(rules['set']['w'],old['fits']['set']['w'],atol=1e-4)
        result[label]=dict(keys=keys,choices=choice,rules=rules)
        print('locked',s,k,label,round(rules['set']['grad'],7),flush=True)
    HERE.mkdir(exist_ok=True)
    assert not root(s,k).exists()
    print('frozen',s,k,write(root(s,k),dict(proof=a.proof,panels=result)),flush=True)
if __name__=='__main__':
    for k in (seeds(sys.argv[1])if len(sys.argv)==2 else [int(sys.argv[2])]):run(sys.argv[1],k)
