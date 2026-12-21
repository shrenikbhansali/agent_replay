"""A learned pointer and a default, trained from action logs. Payload is resolved only after both reads."""
from cl_address import inspect_prompt
from cl_delta import *
TOKENS=(' A',' B',' C',' N',' D',' E',' F',' G')
SLOTS='DEFG'
SUFFIX='\nUse the usual routing policy for this service.'
def render(text):
    before,keys,values,tail=inspect_prompt(text)
    service=before.split('\nService: ',1)[1].split('\n',1)[0]
    who,role=tail.split('\nCustomer: ',1)[1].rsplit('\nCase: ',1)
    role=role.split('. Route:')[0]
    assert role in ('live','review')
    assert len(values)==len(keys)and len(keys)in (0,4)
    table='\n'.join(f'{SLOTS[i]} {k}'for i,k in enumerate(keys)) if keys else '(none)'
    start=('For a live request choose the temporary rule matching the request. '
           'Choose N for a review or no match.\nTemporary rules:\n'+table+'\nCustomer: '+who+
           '\nCase: '+role+'. Rule:')
    end=SUFFIX+'\nService: '+service+'\nCustomer: '+who+'\nUsual route (A, B or C):'
    return start,end,(values if keys else [-1]*4)

def marginal(q,p,values):
    assert q.shape[-1]==5 and p.shape[-1]==3 and values.shape[-1]==4
    present=values[...,0]>=0
    hit=np.eye(3)[values]
    return np.where(present[...,None],q[...,:1]*p+(q[...,1:,None]*hit).sum(-2),p)

def scores(q,p,values):
    # Hard latent read for a diagnostic, plus a simple explicit guard, separately from primary marginal.
    a=marginal(q,p,values)
    actual=values[...,0]>=0
    j=np.where(actual,q.argmax(-1),0)
    index=(j-1).clip(0)
    res=np.where(j>0,np.take_along_axis(values,index[...,None],axis=-1)[...,0],p.argmax(-1))
    return dict(primary=a,hard=np.eye(3)[res],fallback=p)
def check():
    from cl_address import substitute
    for ds in DSETS:
        for c in COHORTS:
            sample=probes(ds,11,c,64)
            for i in range(0,len(sample),5):
                x=[render(r[0])for r in sample[i:i+5]]
                assert x[1][:2]==x[2][:2]
                for k in (1,2,3,4):
                    for off in range(1,3):
                        y=substitute(inspect_prompt(sample[i+k][0]),[(u+off)%3 for u in x[k][2]])
                        assert render(y)[:2]==x[k][:2]
            for s in ('warm','other','empty','mixed'):
                for text,y,_,role,_ in stream(ds,11,s,0,8):
                    pref,end,l=render(text)
                    assert ' -> 'not in pref and pref.count('Customer:')==end.count('Customer:')==1
                    assert role in pref
    from itertools import product
    v=np.array([[-1]*4]+list(product(range(3),repeat=4)))
    r=np.random.default_rng(341)
    for i in range(20):
        q=r.dirichlet(np.ones(5),len(v))
        p=r.dirichlet(np.ones(3),len(v))
        a=marginal(q,p,v)
        for k in range(len(v)):
            raw=q[k,0]*p[k]
            for w,j in zip(q[k,1:],v[k]):
                if j>=0:raw[j]+=w
                else:raw+=p[k]*w
            assert abs(raw-a[k]).max()<1e-11
        assert abs(a.sum(-1)-1).max()<1e-11
    print('PASS marginal, rendering and isolation',len(v)*20)
if __name__=='__main__':check()

