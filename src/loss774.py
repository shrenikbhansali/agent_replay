"""Teacher-forced CE with fixed token weights. Logs raw and weighted sums by presentation and answer segment."""
import sqlite3,math,itertools
from credit773 import t,hx,ARMS
from schoollm import adjust,stepsizes,pack
def weights(info,keys):
    tok=[];label=[]
    for k in keys:
        w,g=info[k]
        tok.extend(w);label.extend(g)
    return tok,label
def classify(w,g):
    acc=[0.]*8;cnt=[0]*8
    for v,j in zip(w,g,strict=True):
        cnt[j]+=1;acc[j]+=v
    return dict(size=cnt,mass=acc,zero=sum(int(x==0)for x in w))
def learn(r,table,steps,a,info):
    import torch
    assert a.policy in ARMS and steps
    r.opt=None
    r.opt=torch.optim.AdamW(r.params,lr=a.lr,weight_decay=.01,fused=True)
    r.net.train();log=[]
    for j,keys in enumerate(steps):
        items=[table[k]for k in keys]
        cost=t.batchcost(items)
        lr=adjust(j,len(steps),a.lr)
        for group in r.opt.param_groups:group['lr']=lr
        r.opt.zero_grad(set_to_none=True)
        seen=0;raw=[0.]*8;weighted=[0.]*8;total=0.
        for group in stepsizes(sorted(items,key=lambda x:len(x[1])+len(x[2])),tokens=3584):
            ids,target,ri,rj=pack(r.tok,group);seen+=ids.numel()
            w,g=weights(info,[x[0]for x in group])
            assert len(w)==len(g)==target.numel() and target.tolist()==[z for x in group for z in x[2]]
            x=r.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
            y=r.net.get_base_model().lm_head(x[ri,rj])
            if a.policy=='B':
                objective=torch.nn.functional.cross_entropy(y.float(),target,reduction='sum')
                ce=torch.nn.functional.cross_entropy(y.detach().float(),target,reduction='none')
            else:
                ce=torch.nn.functional.cross_entropy(y.float(),target,reduction='none')
                mult=torch.as_tensor(w,device=ce.device,dtype=ce.dtype)
                objective=(mult*ce).sum()
            (objective/cost['out']).backward()
            for z,f,h in zip(ce.detach().tolist(),w,g,strict=True):
                raw[h]+=z;weighted[h]+=f*z
            total+=float(objective.detach())
            del x,y,ce,objective
        grad=float(torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True))
        assert seen==cost['padded']and math.isfinite(grad)
        r.opt.step()
        log.append(dict(keys=keys,loss=total/cost['out'],lr=lr,grad=grad,raw=raw,weighted=weighted,
                        **classify(*weights(info,keys)),**cost))
    r.opt.zero_grad(set_to_none=True)
    return log
def check(a,table,steps,trace,info,bill):
    t.check(a,table,steps,trace)
    for keys,r in zip(steps,trace,strict=True):
        audit=classify(*weights(info,keys))
        assert all(r[k]==v for k,v in audit.items())
        assert sum(audit['size'])==r['out']and math.isclose(sum(audit['mass']),r['out'])
        assert math.isclose(sum(r['weighted'])/r['out'],r['loss'],rel_tol=2e-6,abs_tol=1e-7)
        for j,(u,v)in enumerate(zip(r['raw'],r['weighted'],strict=True)):
            assert 0<=v<=2*u+1e-5 and math.isfinite(u)
            if a.policy=='B'or j>=4:assert u==v
            if not audit['size'][j]:assert u==v==0
    for k in ('size','mass'):
        for j in range(8):
            assert math.isclose(sum(x[k][j]for x in trace),bill[k][j],abs_tol=1e-7,rel_tol=1e-9)
    assert sum(x['zero']for x in trace)==bill['n_zero']
