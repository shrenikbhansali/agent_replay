"""Public prompts and synthetic scores only. Check that weak evidence compounds with no greedy signal."""
from cl_rebuild_report import *
from cl_alias_eval import score as projection
if __name__=='__main__':
    s=11;q=public(s,'dev')
    obs=[];rng=np.random.default_rng(171)
    for h in HIST:
        c=np.array([np.where(t==v)[0][0]for t,v in zip(which(q),truth(s,h,'dev'))])
        arr=np.eye(3)[TABLE.T[c]]
        arr[:,:,0]+=50.
        D=dict(dev_0=arr.reshape(-1,3),dev_0_top=arr.argmax(-1).ravel(),
            dev_ask_alphabet=np.zeros((2*H,8)),dev_ask_top=np.full(2*H,-1),
            test_empty_hidden=rng.normal(size=(H,64)),dev_empty_hidden=rng.normal(size=(H,64)))
        d=dict(actions=[0,1,2],aliases={c:i+3 for i,c in enumerate(IDS[8:])})
        picks,sign=evidence(D,d,q);obs.append(sign)
        assert np.all(picks['inv3'].argmax(1)==truth(s,h,'dev'))
        assert np.all(picks['vote81']==27)
        if h==0:
            _,y=expected(s,h,'B','other')
            old=dict(B_fallback=np.repeat(np.eye(3)[y][:,None],3,axis=1))
            data=per_service('test',s,h,2,picks,D,old,'other')
            for x in data['static']:
                if x['access']=='known'and x['method']in ('recorded','inv3','one_at_a_time'):
                    assert x['whole']==x['joint']==1
            assert all(r['identified']for r in data['feedback'])
    for x in hard_limits(s,obs):
        if x['exposure']in ('hard3','hard81','ask','top81'):
            assert x['service_bound']==x['task_bound']==x['all_bound']==.25
    print('All four histories have the same decisions. Score inversion recovers all mappings.')

