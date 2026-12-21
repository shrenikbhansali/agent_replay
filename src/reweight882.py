"""A scalar credit per display, conserved per approved action. Equal computation within a fixed collection."""
import sqlite3,sys,os,math,itertools,collections
import collect881 as start
import schoollm as core
from collect881 import ROOT,Path,hx,put,load,sha,t,inp,gen,config,prior,source,weights,VIEWS
from weights879 import np,METHODS
OUT=ROOT/'results/program/882'
CERT=OUT/'checked.json'
def pins():
    files=(Path(__file__),Path(start.__file__),Path(core.__file__),Path(inp.__file__),Path(weights.__file__),weights.RECORD)
    return {str(f.resolve().relative_to(ROOT)):sha(f)for f in files}
def objective(logits,target,owner,per_token,mass):
    import torch
    losses=torch.nn.functional.cross_entropy(logits.float(),target,reduction='none')
    return (losses*per_token[owner]).sum()/mass
def prepare(tr,record,cycle,experience,rule):
    assert rule in METHODS+'N'
    approval=experience['accept'];targets=experience['action'];marks=experience['ledger']
    msgs,pairs=start.public(record,cycle)
    assert len(approval)==source.NUM[cycle]and pairs.keys()==approval.keys()
    assert set(targets)==inp.responses(approval)and len(targets)==marks['covered']>4
    assert sum(map(sum,approval.values()))==marks['accepted']and marks['total']==4*len(approval)
    sequence=sorted(targets,key=lambda k:hx(['reweight882',cycle,k]))
    blocks=[sequence[i:i+4]for i in range(0,len(sequence),4)]
    groups=[[pairs[k][v]for k in chunk for v in VIEWS]for chunk in blocks]
    # Use the learner's canonicalized proposal only. Each accepted record has a
    # single target even if multiple prompts elicited the successful call.
    lessons=[(pairs[k][v],msgs[pairs[k][v]],targets[k])for k in sequence for v in VIEWS]
    items=core.tokenize(tr,lessons)
    table={x[0]:x for x in items}
    assert len(table)==4*len(sequence)
    assert all(len(x)+len(y)<=3950 for _,x,y in items)
    counts=collections.Counter()
    movements=collections.defaultdict(list)
    credit=[];acc=np.zeros(4);trace=np.zeros(4)
    for chunk,g in zip(blocks,groups,strict=True):
        rs=[table[k]for k in g]
        assert all(len({tuple(x[2])for x in rs[i:i+4]})==1 for i in range(0,len(rs),4))
        y=np.array([approval[k]for k in chunk],dtype=float)
        methods=weights.allocation(y)
        method=rule if rule!='N'else'T'
        w=methods[method];acc+=w.sum(0);trace+=y.sum(0)
        credit.append([float(x)for x in w.ravel()])
        for v,b in methods.items():movements[v].append(float(np.abs(b-y).sum()*.5))
        counts.update(t.batchcost(rs))
    cut={k:dict(moved=sum(v),steps=sum(u>1e-9 for u in v))for k,v in movements.items()}
    assert abs(acc.sum()-marks['accepted'])<1e-6 and counts['n']==4*marks['covered']
    if rule in 'CTN':assert np.allclose(acc,trace)
    bill=dict(**counts,steps=len(blocks),total_credit=marks['accepted'],before=trace.tolist(),after=acc.tolist(),
              movement=cut,credit=hx(credit),batch=hx(groups),tokens=hx(items))
    return table,groups,credit,bill
def update(a,r,table,groups,credit):
    import torch
    r.opt=None
    r.opt=torch.optim.AdamW(r.params,lr=a.lr,weight_decay=.01,fused=True)
    r.net.train();trace=[]
    for j,(g,w)in enumerate(zip(groups,credit,strict=True)):
        rows=[table[k]for k in g]
        mass=round(sum(w))
        assert abs(sum(w)-mass)<1e-8 and mass>0
        eff={k:s/len(table[k][2])for k,s in zip(g,w,strict=True)}
        cost=t.batchcost(rows);lr=core.adjust(j,len(groups),a.lr)
        for h in r.opt.param_groups:h['lr']=lr
        r.opt.zero_grad(set_to_none=True)
        total=0;seen=0
        for batch in core.stepsizes(sorted(rows,key=lambda x:len(x[1])+len(x[2])),tokens=3584):
            ids,target,owners,pos=core.pack(r.tok,batch)
            h=r.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
            logits=r.net.get_base_model().lm_head(h[owners,pos])
            values=torch.tensor([eff[u]for u,_,__ in batch],device=ids.device,dtype=torch.float32)
            loss=objective(logits,target,owners,values,mass)
            loss.backward();total+=loss.detach();seen+=ids.numel()
            del h,logits,loss
        grad=float(torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True))
        assert math.isfinite(grad)and seen==cost['padded']
        r.opt.step()
        trace.append(dict(keys=g,weight=w,total=mass,loss=float(total),lr=lr,grad=grad,**cost))
    r.opt.zero_grad(set_to_none=True)
    r.net.eval()
    return trace
def verify(a,record,table,groups,credit,bill):
    t.check(a,table,groups,record)
    assert len(record)==bill['steps']and sum(r['total']for r in record)==bill['total_credit']
    assert [r['weight']for r in record]==credit
    for j in ('inp','n','out','padded'):assert sum(r[j]for r in record)==bill[j]
    assert all(round(sum(v['weight']))==v['total']and v['grad']>=0 and v['loss']>=0 for v in record)
def selftest():
    # Test unequal action lengths, microbatching across noncontiguous rows,
    # output masks and an independent direct expression for parameter gradients.
    import torch
    torch.set_num_threads(2);torch.manual_seed(35882)
    labels=[]
    for q in [1,7,21,3]:
        for _ in range(4):labels.append(torch.randint(0,17,(q,)))
    tokens=[torch.randn(len(y),13)for y in labels]
    param=torch.randn(13,17,requires_grad=True)
    checks=[]
    for ar in [np.eye(4),np.array([[1,0,0,1],[1,0,1,1],[0,1,1,0],[1,1,1,1]])]:
        for v,w in weights.allocation(ar).items():
            a=torch.tensor(w.ravel(),dtype=torch.float32)
            m=ar.sum()
            direct=0.
            for i in range(len(a)):
                p=(tokens[i]@param).log_softmax(-1)
                direct-=p[torch.arange(len(labels[i])),labels[i]].mean()*a[i]/m
            lhs=torch.autograd.grad(direct,param)[0]
            param.grad=None
            f=0.
            for g in [list(range(j,len(a),3))for j in range(3)]:
                x=torch.cat([tokens[i]for i in g]);y=torch.cat([labels[i]for i in g])
                ix=torch.cat([torch.full_like(labels[i],z)for z,i in enumerate(g)])
                b=a[g]/torch.tensor([len(labels[i])for i in g])
                val=objective(x@param,y,ix,b,m);val.backward();f+=float(val.detach())
            assert np.isclose(float(direct.detach()),f,rtol=1e-6,atol=1e-7)
            z=float(torch.max(abs(param.grad-lhs)))
            assert z<2e-6
            checks.append([v,z])
    return checks
def run():
    sig=pins();cases=selftest()
    assert sig==pins()
    print('gradient checks',len(cases),max(z for v,z in cases),flush=True)
    print('verified',put(CERT,dict(job=os.environ['SLURM_JOB_ID'],proof=sig,gradients=cases)),flush=True)
if __name__=='__main__':os.umask(0o077);run()
