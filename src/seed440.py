"""Public assignment across independent seeds and training conditions."""
from share438 import ROOT,OUT,sha,read,write,NS,setup as previous,seeds,panel,fit,deploy
from draftexec import partition
import sys,itertools,numpy as np
HERE=OUT/'seed440'
ARCH=('MCE','DAB','DMX')
NAMES=tuple(v+str(j)for j in range(3)for v in 'DM')
PAIRS=tuple(itertools.product(NAMES,repeat=2))
def path(s):return HERE/f'choices_{s}.json'
def code():
    z=[ROOT/'src'/(k+'.py')for k in ('seed440','share438','retune','contrastpanel','draftexec','versiontests','querybasis')]
    return {p.name:sha(p)for p in [*z,ROOT/'notes'/'440_independent_pre.md']}
def public(s):
    runs=[];sig=[];orig=[];raw=[];materials=[]
    for k in seeds(s):
        a,t,h=previous(s,k)
        public_fp=read(a.f)
        assert public_fp['inputs']==a.inputs
        sig.append(dict(choices=sha(a.choice),public=sha(a.record),responses=sha(a.f)))
        runs.append(a);raw.append(t);orig.append(h);materials.append(public_fp['fp'])
    r=raw[0]
    ids=r['probe']+r['dev']
    assert all(all(r[j]==t[j]for j in ('probe','dev','old','y'))for t in raw)
    # Join the public execution fingerprints of each SQL candidate. They contain no reference results.
    for t,F in zip(raw,materials):
        assert set(F)==set(ids)
        for u in ids:
            assert F[u][-1]==materials[0][u][-1] and partition(F[u])==t['obs'][u]['eq']
    return NS(ids=ids,runs=runs,s=s,t=r,raw=raw,h=orig,F=materials,
              proof=dict(s=s,code=code(),inputs=sig))
def key(u,v):return u+'-'+v
def setup(x,g):
    keys=[v+'.'+p for v in NAMES for p in g]
    body={};lookup=[]
    for tag in NAMES:
        v,j=tag;num=int(j)
        for h in g:
            c=v+'.'+h;key0=tag+'.'+h
            lookup.append((num,x.runs[num].keys.index(c)))
            body[key0]=x.runs[num].body[c]
    b={key(u,v):[u+'.'+g[0],v+'.'+g[1],v+'.'+g[2]]for u,v in PAIRS}
    obs={}
    for q in x.ids:
        meta=[x.raw[j]['obs'][q]['meta'][idx]for j,idx in lookup]
        ans=[x.F[j][q][idx]for j,idx in lookup]
        obs[q]=dict(meta=meta,eq=partition(ans+[x.F[0][q][-1]]))
    a=NS(keys=keys,body=body,panels=b,dep=set(),w=x.runs[0].w)
    t={**{k:x.t[k]for k in ('probe','dev','old','y')},'obs':obs}
    return a,t
def run(s):
    x=public(s);by={}
    for g in ARCH:
        a,t=setup(x,g);group={}
        for u,v in PAIRS:
            b=panel(a,t,key(u,v))
            rules=dict(set=fit(b,'set'),vote=dict(rule='vote012'))
            C={j:deploy(b,j,w).tolist()for j,w in rules.items()}
            if u==v:
                old=x.h[int(u[1])][u[0]+'_'+g]
                assert all(old['choices'][j]==c for j,c in C.items())
            group[key(u,v)]=dict(choices=C,rules=rules)
            if v==NAMES[-1]:print('fit',s,g,u,flush=True)
        by[g]=group
    HERE.mkdir(exist_ok=True);assert not path(s).exists()
    print('frozen',s,write(path(s),dict(proof=x.proof,config=by)),flush=True)
if __name__=='__main__':run(sys.argv[1])
