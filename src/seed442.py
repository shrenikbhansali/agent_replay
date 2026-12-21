"""Recombine cached TaskBench proposals with different adapters and exactly fixed slot marginals."""
from rule420 import ROOT,HERE as BASE,read,write,sha,load,checked,prepare,fit,deploy,NS,np,sys,dest,sources
from work420 import SEEDS
from seed440 import ARCH,NAMES,PAIRS,key
HERE=BASE/'recombine442'
def path(s):return HERE/f'choices{s}.json'
def code():
    return {p.name:sha(p)for p in [ROOT/'notes'/'442_tool_replicas_pre.md']+
        [ROOT/'src'/(k+'.py')for k in ('seed442','seed440','rule420','check420','retune','versiontests')]}
def collect(s):
    out=[];proof={};parents=[]
    for k in SEEDS:
        b=checked(s,k)
        p=read(dest(s,k))
        assert p['sources']==sources(s,k)
        parents.append(p['panels'])
        out.append(b['body'])
        proof[str(k)]=sha(dest(s,k))
    return NS(s=s,parents=parents,raw=out,p=load(),proof=dict(s=s,files=proof,code=code()))
def panel(x,g,u,v):
    ids=[u,v,v]
    data={'Z.'+t:x.raw[int(c[1])][c[0]+'.'+t]for c,t in zip(ids,g)}
    assert len(data)==3
    return prepare(x.p,data,'Z',g)
def run(s):
    x=collect(s)
    records={}
    for g in ARCH:
        group={}
        for u,v in PAIRS:
            b=panel(x,g,u,v)
            w=fit(b,'set')
            C={k:deploy(b,k,h).tolist()for k,h in [('set',w),('vote',dict(rule='vote012'))]}
            if u==v:
                old=x.parents[int(u[1])][u[0]+'_'+g]
                assert all(old['choices'][j]==c for j,c in C.items())
                assert np.allclose(old['fits']['set']['w'],w['w'],atol=1.e-4)
            group[key(u,v)]=dict(choices=C,fit=w)
            if v==NAMES[-1]:print('locked',s,g,u,flush=True)
        records[g]=group
    HERE.mkdir(exist_ok=True)
    assert not path(s).exists()
    print('frozen',s,write(path(s),dict(proof=x.proof,calls=records)),flush=True)
if __name__=='__main__':run(sys.argv[1])
