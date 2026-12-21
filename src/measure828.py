"""Estimate the other-format effect and in-format effect with the same 55-room bootstrap as 787."""
import sqlite3,sys,os,itertools,math
import mark827 as grade
from mark827 import ROOT,Path,load,sha,hx,put,sheet,write,ARMS,FIELDS,view,FORMS,design
import complete787 as paired
from complete787 import np
OUT=ROOT/'results/program/828'
input_rows=view(paired.input_rows,grade=grade,ARMS=ARMS)
def arrange(tables):
    # Keep the order of the design. The established array constructor checks lengths against B.
    remap=lambda k:'B' if k=='BF'else k
    obj={k:{remap(v):r for v,r in d.items()}for k,d in tables.items()}
    return view(paired.arrange,ARMS=tuple(map(remap,ARMS)))(obj)
def plan():
    result={}
    for name,sign in [('other',1),('own',0)]:
        total={}
        for i,form in enumerate(FORMS):
            pos=1-i if sign else i
            x={a+form:(1 if p[pos]=='+'else -1)/2 for a,p in design.TREAT.items()if a!='B'}
            assert sum(x.values())==0
            result[name+'_'+form]=x
            total.update({k:v/2 for k,v in x.items()})
        result[name]=total
    for i,f in enumerate(FORMS):
        result['A-M_'+f]={'A'+f:1,'M'+f:-1}
        result['P-Q_'+f]={'P'+f:1,'Q'+f:-1}
        result['interaction_'+f]={'A'+f:.5,'M'+f:.5,'P'+f:-.5,'Q'+f:-.5}
        result['other_if_plus_'+f]={'A'+f:1,('P'if i==0 else'Q')+f:-1}
        result['other_if_minus_'+f]={('Q'if i==0 else'P')+f:1,'M'+f:-1}
    result['A-M']={'AF':.5,'AL':.5,'MF':-.5,'ML':-.5}
    result['own-other']={u:result['own'][u]-result['other'][u]for u in result['own']}
    for a in design.ARMS:
        result[a+'_L-F']={a+'L':1,a+'F':-1}
        if a!='B':result[a+'-B']={a+'F':.5,a+'L':.5,'BF':-.5,'BL':-.5}
    for k in ARMS:
        assert result['own'].get(k,0)+result['other'].get(k,0)==result['A-M'].get(k,0)
    assert all(sum(x.values())==0 and set(x)<=set(ARMS)for x in result.values())
    return result
def analyze(m,orders,tables):
    z=view(paired.analyze,ARMS=ARMS,arrange=arrange,plan=plan)(m,orders,tables)
    index={}
    for r in z['effects']:
        k=(r['group'],r['metric'],r['view'])
        index.setdefault(k,{})[r['contrast']]=r['value']
    for x in index.values():
        assert abs(x['own']+x['other']-x['A-M'])<1e-10
        for f in FORMS:
            assert abs(x['own_'+f]+x['other_'+f]-x['A-M_'+f])<1e-10
            assert abs(2*x['other_'+f]-x['other_if_plus_'+f]-x['other_if_minus_'+f])<1e-10
    for k,g in itertools.groupby(z['byorder'],key=lambda r:(r['order'],r['group'])):
        rows=list(g)
        assert len(rows)==len(ARMS)*2
        for target in paired.TARGETS:
            vals={(r['arm'],r['view']):r[target] for r in rows}
            for contrast,terms in plan().items():
                direct,assist=[sum(v*vals[a,h]for a,v in terms.items())for h in 'DR']
                z['orders'].append(dict(model=m,order=k[0],group=k[1],metric=target,contrast=contrast,D=direct,R=assist,gain=assist-direct))
    return z
main=view(paired.main,analyze=analyze,input_rows=input_rows,OUT=OUT,__file__=__file__)
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])
