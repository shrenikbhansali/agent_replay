from cl_catalog import *
from cl_address import find,load
def test(t,s):
    h=history(t,s)
    assert fp(h)==load(find(t,'olmo1',s,'other',REPLAY)/'complete.json')['train']['fp']
    info=prepare(h)
    blinded=[x[:2]for x in h]
    assert prepare(blinded)==info
    plan=design_for(info,t,s)
    n,m=plan['order'].shape;g=plan['panels'].shape[1]
    rng=np.random.default_rng(s)
    sim=rng.dirichlet(np.ones(m),size=n)
    p=np.take_along_axis(sim,plan['panels'].reshape(n,g*4),axis=1).reshape(n,g,4)
    defl=rng.dirichlet(np.ones(3),size=(n,g))
    style=plan['maps'][:,:,design()]
    log=(1-p.sum(2))[...,None,None]*defl[:,:,None,:]+(np.eye(3)[style]*p[:,:,None,:,None]).sum(-2)
    assert np.max(abs(panel_votes(log,plan)-sim))<1e-12
    best=rng.integers(m,size=n)
    code=BOOK[plan['codes'][np.arange(n),best]]
    for i in range(n):
        which=rng.choice(9,2,replace=False);code[i,which]=(code[i,which]+rng.integers(1,3,size=2))%3
    test=np.eye(3)[code]
    shot=(plan['order']==best[:,None])*1.
    winners,aux=infer(info,plan,dict(panel=log,code=test,choice=shot))
    assert np.array_equal(winners['choice'],best)and np.array_equal(winners['code'],best)
    for k in ('panel','code','choice'):
        few=prompts({**info,'items':info['items'][:17]},plan,k)
        assert len(few)==17*dict(panel=3*g,code=9,choice=1)[k]
    ref=build(info,h,winners,t,s,'consistent')
    for a in (*CAT,'uniform'):
        x=build(info,blinded,winners,t,s,a)
        if a in EXTRA and a!='literal':assert x==ref
        for j,row in enumerate(x):
            prompt,y=blinded[row['index']]
            z,o,n,v,w,r,suf=parse(row['text'])
            assert row['fallback']==y and (a=='literal'or z+'(none)'+suf==prompt)
            assert n[row['slot']]==info['catalog'][o][row['key']]
            assert row['target']==v[row['slot']]
            if a=='literal':assert w==n[row['slot']]
            assert row['index']//(B+REPLAY)==j//AUG
    print(t,s,len(h),len(info['items']),m,g,aux['ambiguous'].sum(),aux['empty'].sum(),fp(info),fp(ref))
if __name__=='__main__':
    for t,s in product(DSETS,SEEDS):test(t,s)
    print('catalog checked')
