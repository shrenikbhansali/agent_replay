"""Find a short three-round witness for the 5-row comparison.

This file uses LP synthesis only. See tests/check_tail_witness.py, a
separate, standard-library, labeled-table verifier that needs no solver.
"""
import sys,json,math
from collections import defaultdict
import tail_game as t
from fractions import Fraction as F

D=10**11
path=t.ROOT/'five_full.json'


def key(k):
    return ''.join(str(int(v)) for v in k)


def grid(v):
    w=[max(0.,float(x)) for x in v]
    if sum(w)==0:w[0]=1
    y=[round(D*x/sum(w)) for x in w]
    y[w.index(max(w))]+=D-sum(y)
    assert sum(y)==D and min(y)>=0
    return y


def synth(g,nums,pay):
    terms=[t.terminal(g,F(r,8)) for r in nums]
    data=[]
    old=t.linprog
    def capture(*a,**k):
        fit=old(*a,**k)
        data.append(fit)
        return fit
    t.linprog=capture
    try:
        result=t.solve(g,terms,[1/v for v in pay])
    finally:
        t.linprog=old
    fit,=data
    print(nums,result['lo'],result['hi'])
    dual=grid(-fit.ineqlin.marginals)
    prior=[{} for r in nums]
    for i,x in enumerate(dual):
        if x:
            e,j=divmod(i,len(g.tables))
            prior[e][key(g.tables[j])]=x
    acts={}
    reachable={0}
    for i,(depth,h) in enumerate(g.states[:g.I]):
        if i not in reachable:continue
        a,b=g.split[i:i+2]
        rows={}
        for j,mass in enumerate(grid(fit.x[a:b]),a):
            if mass:
                rows[key(g.choices[j])]=mass
                reachable.update(map(int,g.P.indices[g.P.indptr[j]:g.P.indptr[j+1]]))
        acts[str(depth)+key(h)]=rows
    pos=g.J
    decoders=[]
    for num,q in zip(nums,terms):
        opts=sorted({8*v[1]+num*max(1,v[1]+v[3]) for v in g.tables})
        result={}
        for i,(depth,h) in enumerate(g.states[g.I:]):
            if i+g.I not in reachable:continue
            a,b=q.incidence.indptr[i:i+2]
            rows={}
            for o,mass in zip(q.choices[a:b],grid(fit.x[pos+a:pos+b])):
                if mass:rows[str(opts[o])]=mass
            result[key(h)]=rows
        pos+=len(q.choices)
        decoders.append(result)
    return dict(numerators=nums,prior=prior,masks=acts,answers=decoders)


if __name__=='__main__':
    g=t.Game(5,3,1)
    full=t.Game(5,5,1)
    obj=dict(denom=D,cases=[])
    for levels,factors in [([2],[1]),([3],[1]),([2,3],[21/5,11])]:
        plan=synth(g,levels,factors)
        # A least favorable prior for three batches can be suboptimal
        # for arbitrary feedback even when the minimax values agree.
        lower=synth(full,levels,factors)
        plan['prior']=lower['prior']
        obj['cases'].append(plan)
    phi=json.dumps(obj,sort_keys=True,indent=1)
    if path.is_file():assert json.loads(path.read_text())==obj
    else:path.write_text(phi+'\n')
    print(path,len(phi))

