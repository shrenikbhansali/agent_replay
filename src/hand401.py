"""400. A fixed grammar informed by the historical edit frequencies. No learned rewrites needed.
Applies only to single SELECT drafts. Emitted programs still pass the same bounded interpreter."""
from treeops import parse,render,exp
def hand(x):
    if x is None:return []
    result=[];seen=set([render(x)])
    cols=x.expressions
    def edit(**updates):
        y=x.copy()
        for k,t in updates.items():
            if isinstance(t,list):t=[r.copy()for r in t]
            elif isinstance(t,exp.Expression):t=t.copy()
            y.set(k,t)
        z=render(y)
        if z not in seen and len(z)<=2200:
            result.append(z);seen.add(z)
    if len(cols)>1:
        edit(expressions=cols[:-1]);edit(expressions=cols[1:])
        edit(expressions=[cols[1],cols[0]]+cols[2:])
        edit(expressions=[cols[0]])
        edit(expressions=[cols[-1]])
        edit(expressions=list(reversed(cols)))
    if cols and all(isinstance(v,exp.Column)for v in cols):
        if len(cols)==1:
            edit(expressions=[exp.Count(this=exp.Distinct(expressions=[cols[0].copy()]))])
        edit(expressions=[exp.Count(this=exp.Star())])
    edit(distinct=None if x.args.get('distinct')else exp.Distinct())
    for i,v in enumerate(cols):
        if isinstance(v,exp.Count):
            def swap(z):edit(expressions=cols[:i]+[z]+cols[i+1:])
            value=v.this
            if isinstance(value,exp.Distinct):
                if value.expressions:
                    swap(exp.Count(this=value.expressions[0].copy()))
                    swap(value.expressions[0])
            elif isinstance(value,exp.Column):
                swap(exp.Count(this=exp.Distinct(expressions=[value.copy()])))
                swap(value)
            swap(exp.Count(this=exp.Star()))
    order=x.args.get('order')
    if order and order.expressions:
        z=order.copy()
        for e in z.expressions:
            desc=bool(e.args.get('desc'))
            e.set('desc',not desc);e.set('nulls_first',desc)
        edit(order=z);edit(order=None)
        if not x.args.get('limit'):edit(limit=exp.Limit(expression=exp.Literal.number(1)))
    if x.args.get('limit'):edit(limit=None,offset=None)
    if x.args.get('group')and not x.args.get('having'):edit(group=None)
    elif len(cols)>1 and not x.args.get('group'):
        group=[c.copy()for c in cols if isinstance(c,exp.Column)]
        if group and len(group)<len(cols):edit(group=exp.Group(expressions=group))
    return result
if __name__=='__main__':
    samples=['SELECT a,b FROM t','SELECT a FROM t','SELECT count(DISTINCT b) FROM t',
        'SELECT a, count(b) FROM t GROUP BY a ORDER BY count(b) DESC LIMIT 1']
    for s in samples:
        L=hand(parse(s));print('tested',s,len(L))
        assert L and all(parse(t)is not None for t in L)
    assert 'SELECT COUNT(DISTINCT a) FROM t'in hand(parse(samples[1]))
