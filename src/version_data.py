"""Static log and history substitution. The learner receives no outcome program."""
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'autoresearch'))
from lab.worlds import Observation, TRAIN, flat, forks, prompt, outcome
from optional.model import dev
from binding_probe import build_grid

ARMS=('static','middle','substitute','forward','wrong','fixed')
VALUES=tuple(range(6,35,2))  # 21 and all odd thresholds absent
GROUPS=(('audit',True,8),('pending',True,8),('new',True,12),('new',False,2),('replay',True,2))
PATTERNS=('same','old','live','independent','restore')


def draw(seed,step,bs=32):
    """One logged policy and one verified answer per record. No projections needed."""
    assert bs%32==0
    rng=Random(seed*1000003 + 1709*step)
    for kind,valid,num in GROUPS:
        group=[]
        for _ in range(num*(bs//32)):
            p=rng.choice(VALUES)
            o=Observation(rng.choice(TRAIN),p,p,rng.randint(1,38),kind,valid,rng.randint(1,35),p)
            group.append((o,outcome(o)))
        yield group


def versions(p, q, r, pattern, source):
    """Return (original, interim, latest). The chosen source is untouched."""
    if pattern=='same':return p,p,p
    if pattern=='restore':return p,q,p
    old,live=(p,q) if source=='old' else (q,p)
    middle={'old':old,'live':live,'independent':r}[pattern]
    return old,middle,live


def substitute(group,rng,arm):
    """The only call to the oracle on altered cases is in the explicitly named forward arm."""
    n=len(group)
    perm=list(range(n))
    rng.shuffle(perm)
    # The cyclic offsets are different, so the three positions derive from different records.
    a,b=rng.sample(range(1,n),2) if n>=3 else (1,1)
    pat=rng.choice(PATTERNS)
    out=[None]*n
    for j,i in enumerate(perm):
        o,y=group[i]
        p=o.original
        q=group[perm[(j+a)%n]][0].original
        r=group[perm[(j+b)%n]][0].original
        src='old' if o.kind=='audit' else 'live'
        if arm=='static':v=(p,p,p)
        elif arm=='middle':v=(p,q,p)
        elif arm=='forward':v=versions(p,q,r,pat,'old')
        elif arm=='substitute':v=versions(p,q,r,pat,src)
        elif arm=='wrong':v=versions(p,q,r,pat,'live' if src=='old' else 'old')
        elif arm=='fixed':
            # An explicit support violation. Only verified 21-day records are used for outcomes.
            assert p==21
            v=versions(p,rng.choice(VALUES),rng.choice(VALUES),pat,src)
        else:raise ValueError(arm)
        new=replace(o,original=v[0],interim=v[1],latest=v[2])
        out[i]=(new, outcome(new) if arm=='forward' else y)
    return out


def batch(seed,step,arm,bs=32):
    rng=Random(seed*8453 + step*13217 + 319)
    rows=[]
    for group in draw(seed,step,bs):
        if arm=='fixed':
            records=[replace(o,original=21,interim=21,latest=21) for o,_ in group]
            group=[(o,outcome(o)) for o in records]
        rows.extend(substitute(group,rng,arm))
    return rows


def alternate(o):
    verb={'audit':'review at intake','new':'fresh application','replay':'duplicate payment','pending':'unexecuted proposal'}[o.kind]
    return (f"Service: {o.domain}. Active limit = {o.latest} days inclusive. "
            f"At intake the limit was {o.original} days, then it was {o.interim} days. "
            f"Ignore the separate {o.unrelated}-day filing window. "
            "Reviews use the intake policy. Fresh and pending cases use the active one. "
            "Unverified cases and duplicate payments are barred. "
            f"Evaluate this {verb}. Elapsed: {o.age} days. Verification: {'yes' if o.verified else 'no'}. "
            "Does it qualify? Reply Y or N. Answer:")


def resolve(o):
    v=o.original if o.kind=='audit' else o.latest
    return replace(o,original=v,interim=v,latest=v)


def evaluation(seed):
    varied=list(forks(seed+1000000,64))
    fixed=list(dev(seed,64,'repeat'))
    resolved=[tuple(tuple(map(resolve,side)) for side in pair) for pair in varied]
    return dict(varied=(varied,prompt),fixed=(fixed,prompt),resolved=(resolved,prompt),
                para=(varied,alternate),grid=(build_grid(seed),prompt))


def validate(seed,steps=256,bs=32):
    # Validation only. No validation outputs or computed counterfactual labels enter training.
    info={}
    for arm in ARMS:
        h=hashlib.sha256()
        err=0
        moved=0
        cases=0
        for t in range(steps):
            raw=batch(seed,t,'static',bs)
            new=batch(seed,t,arm,bs)
            assert len(new)==bs
            if arm!='fixed':
                for field in ['original','interim','latest']:
                    assert Counter((o.kind,o.verified,getattr(o,field)) for o,_ in new)==Counter((o.kind,o.verified,o.original) for o,_ in raw)
            for (orig,gold),(o,y) in zip(raw,new):
                h.update(bytes([y]))
                assert (o.domain,o.age,o.kind,o.verified,o.unrelated)==(orig.domain,orig.age,orig.kind,orig.verified,orig.unrelated)
                if arm not in ('forward','fixed'): assert gold==y
                err+=outcome(o)!=y
                moved+=int(o.original!=o.latest)
                cases+=1
        if arm=='wrong':assert err>0
        else:assert not err,(arm,err)
        info[arm]=dict(cases=cases,contradictions=err,changed_records=moved,label_digest=h.hexdigest())
    return info


if __name__=='__main__':
    print(json.dumps(validate(11,64),indent=2))
