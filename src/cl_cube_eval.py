"""Pure functions for full-grid behavior and orthogonal regression. Only assess() sees labels."""
from cl_cube import *
from cl_recovery_score import address_stats,overlap
from cl_recovery import gap

TABLE=ACTIONS_ALL
ROWS=np.arange(M)
HOT=np.eye(3)[TABLE]-1/3
NAMES=('original','direct','inv3','inv9','prob3','lex','two','rot')
CALLS=(1,1,4,10,4,1,3,4)
def argfull(z):
    return np.stack([z[q].argmax(2)for q in BLOCKS],axis=1)
def calc(z,cuts,lex):
    """Return (n,3,81) live, unrelated and review choices. No access to desired actions."""
    direct=argfull(z);n=len(direct)
    prior=z['blank'][:,0].argmax(-1)
    blank=np.broadcast_to(prior[:,None],(n,M))
    answer={'original':direct}
    def insert(a):
        return np.stack([a[:n],a[n:],blank],axis=1)
    a=np.concatenate([z['match'],z['other']],axis=0).astype(np.float64)
    answer['direct']=insert(a.argmax(2))
    fallback=np.vstack([blank,blank])
    res=address_stats(a[:,position(np.concatenate([DESIGN[x]for x in ('code3','code9')]))])
    res['lex']=lex.argmax(1),gap(lex)
    for k in NAMES[2:6]:
        j,signal=res[k]
        q=np.where(signal[:,None]>cuts[k],TABLE.T[j],fallback)
        answer[k]=insert(q)
    cycle=np.stack([a[:,position((TABLE+j)%3)]for j in range(3)],axis=2).reshape(-1,3,3)
    for k,f in [('two',difference),('rot',combine)]:
        step=f(cycle)
        use=gap(step).reshape(2*n,M)>cuts[k]
        q=np.where(use,step.argmax(-1).reshape(2*n,M),fallback)
        answer[k]=insert(q)
    assert tuple(answer)==NAMES and all(v.shape==(n,3,M)for v in answer.values())
    return prior,answer

def arrays(p):
    n=len(p)
    col=np.array([x['slot']for x in p])
    blank=np.array([x['usual']for x in p])
    actual=np.array([[x['actual'][v]for v in VIEWS[1:]]for x in p])
    z=TABLE.T[col]
    idx=np.arange(n)
    places=np.arange(4)[None,:]!=col[:,None]
    weights=np.array([27,9,3,1])[col,None]
    confirmation=ROWS[None,:]+(blank[:,None]-z)*weights
    # Fill the slot with the undisturbed default, leaving all other values unchanged.
    assert np.array_equal(confirmation[idx,actual[:,1]],actual[:,0])
    assert np.array_equal(z[idx,actual[:,1]],z[idx,actual[:,3]])
    assert (z[idx,actual[:,1]]!=blank).all()
    ordinary=np.array([x['initial']for x in p])
    match=lambda t:np.all((TABLE[None,:,:]==t)|~places[:,None,:],axis=-1)
    collisions=(places[:,None,:]&(TABLE[None,:,:]==z[:,:,None])).any(axis=-1)
    special=dict(tied=collisions,alone=~collisions,all_default=match(blank[:,None,None]),
                  all_own=match(ordinary[:,None,:]),all_changed=np.all((TABLE[None,:,:]!=ordinary[:,None,:])|~places[:,None,:],axis=-1))
    away=z!=blank[:,None]
    # all_default implies an isolated key when an override is requested.
    assert np.all((special['all_default']&away).sum(1)==2)
    assert np.all((special['all_own']&away).sum(1)==2)
    assert np.all((special['all_changed']&away).sum(1)==16)
    return col,blank,actual,z,confirmation,weights,special

def behavior(d,answer,details):
    col,blank,actual,z,confirmation,w,special=details
    n=len(z);idx=np.arange(n)
    live,other,review=answer.transpose(1,0,2)
    correct=live==z
    x=other==blank[:,None]
    r=review==blank[:,None]
    changed=z!=blank[:,None]
    played=correct[idx[:,None],confirmation]
    # Relative to the target slot the three unmatched actions on the irrelevant board are equiprobable.
    u=sum(x[idx[:,None],confirmation+(j-blank[:,None])*w].astype(float)for j in range(3))/3
    b=d==blank
    l=correct[idx,actual[:,0]]
    e=correct[idx,actual[:,1]]
    a=x[idx,actual[:,2]]
    v=r[idx,actual[:,3]]
    cases=dict(D=b,listed=l,edited=e,irrelevant=a,review=v,F2=l&e,R3=l&a&v,J5=b&l&e&a&v,
        F81=correct.all(1),U81=x.all(1),V81=r.all(1),R81=x.all(1)&r.all(1)&played.all(1),J244=correct.all(1)&x.all(1)&r.all(1)&b,
        mean_live=correct.mean(1),mean_other=x.mean(1),mean_review=r.mean(1),
        mean_changed=correct[changed].reshape(n,-1).mean(1),mean_confirm=correct[~changed].reshape(n,-1).mean(1),
        mean_F=(played&correct)[changed].reshape(n,-1).mean(1),mean_J=((played&correct&r&b[:,None])*u)[changed].reshape(n,-1).mean(1),
        constant=(np.ptp(live,1)==0),always_default=(live==blank[:,None]).all(1),
        any_projection=(live[:,:,None]==TABLE[None]).all(1).any(1),
        stale=((live==blank[:,None])&changed).sum(1)/changed.sum(1))
    cases.update(other_constant=cases['constant']&~cases['always_default'],
                 wrong_projection=cases['any_projection']&~cases['F81'],
                 mixed=~(cases['any_projection']|cases['constant']),
                 pair_pass_grid_fail=cases['F2']&~cases['F81'],joint_pass_grid_fail=cases['J5']&~cases['J244'])
    assert (sum(cases[h].astype(int)for h in ('F81','other_constant','wrong_projection','always_default','mixed'))==1).all()
    assert np.all(cases['F81']<=cases['F2'])and np.all(cases['J244']<=cases['J5'])
    for k,vv in special.items():
        g=vv&changed
        assert np.all(g.sum(1)>0)
        cases['F_'+k]=np.sum(played&correct&g,1)/g.sum(1)
    return cases

def fit(z,table):
    # All arrays refer to a single list mode. Estimate all terms without supervision.
    z=center(z.astype(np.float64))
    if table=='full':
        use=ROWS
        w=1.5*np.einsum('nta,tia->ni',z,HOT)/M
    else:
        use=position(DESIGN[table])
        w=estimate(table,z[:,use])
    b=z[:,use].mean(1)
    pred=b[:,None,:]+np.einsum('ni,tia->nta',w,HOT)
    return z,use,b,w,pred

def exact_margin(z,wanted):
    h=np.eye(3,dtype=bool)[wanted]
    a=np.take_along_axis(z,wanted[:,:,None],axis=2)[:,:,0]
    return (a-np.where(h,-np.inf,z).max(2)).min(1)

def functionals(logits,table,col,blank,matched):
    z,use,b,w,pred=fit(logits,table)
    n=len(z);idx=np.arange(n)
    target=TABLE.T[col] if matched else np.broadcast_to(blank[:,None],(n,M))
    h=w[idx,col];m=np.abs(w).sum(1)
    other=np.where(np.eye(3,dtype=bool)[blank],-np.inf,b).max(1)
    bias=b[idx,blank]-other
    margin=h-(m-abs(h))-np.ptp(b,1)if matched else bias-m
    observed=exact_margin(z,target)
    bound=np.ptp(z-pred,2).max(1)
    assert np.allclose(exact_margin(pred,target),margin,rtol=1.e-9,atol=1.e-9)
    assert (np.abs(observed-margin)<=bound+1.e-9).all()
    yes=margin-bound>1.e-9
    no=margin+bound< -1.e-9
    right=(z.argmax(2)==target).all(1)
    assert not (yes&~right).any()and not (no&right).any()
    keep=np.setdiff1d(ROWS,use)if table!='full'else ROWS
    delta=z[:,keep]-b[:,None,:];rest=z[:,keep]-pred[:,keep]
    en=lambda v:(v*v).sum(2).mean(1)
    var=en(delta);rem=en(rest)
    orig=en(z-b[:,None,:]);mass=2/3*(w*w).sum(1)
    if table=='full':
        assert np.allclose(rem+mass,var,atol=1.e-10)
        assert np.allclose(en(z),(b*b).sum(1)+var)
    chosen=w.argmax(1)
    own=(chosen==col)if matched else np.zeros(n,dtype=bool)
    return dict(accuracy=(pred[:,keep].argmax(2)==z[:,keep].argmax(2)).mean(1),
        assignment_E=var,error_E=rem,intercept_E=(b*b).sum(1),copy_E=mass,key_E=2/3*h*h if matched else np.zeros(n),
        whole_E=orig,explained=1-rem/np.maximum(var,1.e-14),key_ok=own,max_w=w.max(1),gap=gap(w),
        true_w=h if matched else np.zeros(n),bias=bias,bias_range=np.ptp(b,1),abs_sum=m,
        margin=margin,observed_margin=observed,bound=bound,
        exact=right,predict=margin>0,certified=yes,refuted=no,undecided=~yes&~no,
        prediction_agreement=(margin>0)==right,strict=observed>0,decision_constant=np.ptp(z.argmax(2),axis=1)==0)

