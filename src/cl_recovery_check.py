"""Test readouts on models with an unknown, strongly biased fallback. Independent of training."""
from cl_recovery_score import *
def trial():
    ds='bank';s=11
    I=inputs(ds,s,'new');M=len(I['masked'])
    rng=np.random.default_rng(2244)
    index=rng.integers(0,4,M)
    b=3*rng.normal(size=(M,1,3))
    coeff=np.full((M,1,1),2.)
    # Mark live nonmatching cases according to instrumentation; all calibration cases are negative.
    void=np.r_[np.arange(2,H*3,3),np.arange(H*3,H*3+Q*2)]
    coeff[I['mapping'][void]]=0.
    design=np.vstack([DESIGN['code3'],DESIGN['code9']])
    z=b+coeff*np.eye(3)[design[:,index].T]
    v=I['values'][np.arange(H*3+Q*2),index[I['mapping']]]
    a=(v[:,None]+np.arange(3))%3
    r=b[I['mapping']]+coeff[I['mapping']]*np.eye(3)[a]
    allq=np.zeros((H,5,3))
    allq[:,1:4]=r[:H*3,0].reshape(H,3,3)
    control=rng.normal(size=(2*Q,2,3));control[:,1]=r[3*H:,0]
    log=dict(code=z,rotation=r[:,1:],negative=control,control=allq)
    p,meta,choice,strength=decide(I,log)
    active=I['mapping'][:H*3:3]
    for kind in ['inv3','inv9','corr3','corr9']:
        assert np.array_equal(choice[kind],index[active])
    for kind in ['inv3','inv9','rot','two','corr3','corr9']:
        assert np.array_equal(p[kind][:,1:3],v[:H*3].reshape(H,3)[:,:2])
        assert meta[kind]['apply']==1. and meta[kind]['cal_trigger']<=.1
    # Reading the logged answer in the review or the action on a second trial is not allowed.
    log['control'][:,4]=123.
    log['control'][:,2]=rng.normal(size=(H,3))
    q,_,_,_=decide(I,log)
    for k in p:
        cols=[0,1,3]
        assert np.array_equal(p[k][:,cols],q[k][:,cols]),k
    print('methods',len(p),'checked nuisance invariance in exact model, calibration, slots and separate live queries')
if __name__=='__main__':trial()
