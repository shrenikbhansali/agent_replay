"""Diagnostic local constants induced by a frozen corpus. Not an implemented audit policy."""
from stats_io import *
import argparse
import local_game as lg
import missed as m
import menu
import math


def cohort(case):
    count=case.count
    A,f,g,h,hb=m.instance(case.q)
    types=[];laws=[];ms=[]
    for tab,nu,z in zip(f,case.law,count):
        if not z:continue
        kind,mu,keep,valid=lg.reachable(menu.Kind(A,tab),A@nu)
        if kind.nullity>0:types.append(kind);ms.append(mu);laws.append(nu[keep])

    # Exactly identifiable strata need no paid budget at leading order.
    # Give the remaining types their original score scales after renormalizing.
    mass=np.array([z/case.n for z,tab,nu in zip(count,f,case.law) if z and
                          lg.reachable(menu.Kind(A,tab),A@nu)[0].nullity>0])
    assert len(types)==len(mass) and len(types)>0
    w=mass/mass.sum()
    types=[menu.Kind(t.A,t.f*mass.sum()) for t in types]
    scale=20. if case.q==2 else 1.
    scaled=[menu.Kind(t.A,t.f*scale) for t in types]
    Q,mixt,_=lg.dual(types,w,ms)
    p=menu.batch_at(scaled,w,ms,floor=1e-6)
    post=menu.verify_batch(scaled,w,ms,p,tol=3e-5*scale**2)/scale**2
    qb=np.sqrt(max(0.,p['value']))/scale
    q_checked=np.sqrt(max(0.,max(post)))
    assert abs(qb-Q)<1e-5 and abs(Q-q_checked)<3e-5,(Q,qb,q_checked)
    # The parameterized common-law and oracle support functions avoid
    # solving a non-convex program over (lambda, nu).
    def make(p):
        fun=[]
        for j,(t,mu) in enumerate(zip(types,ms)):
            if t.nullity==0:fun.append(lambda x:0.)
            else:fun.append(lg.Common(t,mu,None if p is None else p[j]))
        return lambda x:sum(r*f(x) for r,f in zip(w,fun))
    c=lg.max_two(make(None))
    oracle=lg.max_two(make(laws))
    G,_,_=lg.dual(types,w,ms,fixed=laws)
    # Guard against small numerical dual contributions from singular oracle states.
    assert abs(G-oracle['lower'])<2e-5,(G,oracle['lower'])
    Gprimal,checked,_=lg.oracle(scaled,w,ms,laws,floor=1e-5)
    Gprimal/=scale
    checked/=scale
    assert abs(Gprimal-G)<5e-5 and abs(max(checked)-Gprimal)<6e-5,(Gprimal,G,checked)
    assert oracle['upper']<=c['lower']+1e-5 and c['upper']<=Q+1e-5
    if case.q==2:
        assert abs(c['lower']-Q)<8e-6
        def formula(a):return a[2]+math.hypot(a[0],a[1])
        # The two opposite cell minima are adjacent, always selecting a rarest endpoint.
        x,y=np.min(case.law[:,[0,3]],axis=1),np.min(case.law[:,[1,2]],axis=1)
        eps=case.count/case.n
        assert abs(formula(eps*np.sqrt(x*y))-G)<1e-5
        assert abs(formula(eps*(x+y)/2)-Q)<1e-5
    gl=m.certify(count,case.q,L=2048)
    assert c['upper']<=gl['C_hi']+1e-5 and Q<=gl['Q_hi']+1e-5
    assert c['upper']-c['lower']<1e-5 and oracle['upper']-oracle['lower']<1e-5
    return dict(**case.key,q=case.q,n=case.n,C=gl['C_lo'],Q=gl['Q_lo'],C_local=c['lower'],Q_local=Q,
            C_local_upper=c['upper'],G=oracle['lower'],G_upper=oracle['upper'],Q_primal=qb,Q_rechecked=q_checked,
            G_primal=Gprimal,G_rechecked=max(checked),G_dual=G,lambda_C=c['x'][0]**2,
            lambda_G=oracle['x'][0]**2,lambda_Q=mixt[0],grid_C=c['calls'],grid_G=oracle['calls'],
            global_cost=gl['multiplier_low'],local_cost=(Q/c['lower'])**2)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('data')
    parser.add_argument('model',nargs='?',default='all')
    parser.add_argument('seed',nargs='?',type=int,default=0)
    a=parser.parse_args()
    rows=[]
    path=RES/'local_v2'
    path.mkdir(exist_ok=True)
    name='_'.join([a.data,a.model,str(a.seed)])
    for model in (['olmo1','olmo7'] if a.model=='all' else [a.model]):
        for case in m.stream(a.data,model,[a.seed] if a.seed else ([11] if model=='olmo7' else [11,23,47])):
            print('start',case.key,case.q)
            v=cohort(case);rows.append(v)
            print('G C(m) Q(m) C Q local_cost',*[round(v[k],6) for k in ('G','C_local','Q_local','C','Q','local_cost')])
            write('local_v2/'+name+'.csv',rows)
    print('done',len(rows))


if __name__=='__main__':main()
