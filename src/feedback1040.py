"""Online one-step routing with stochastic rewards and finite-action controls."""
import os,sys,math,sqlite3,itertools,time
from pathlib import Path
import numpy as np
import scope1038 as agent
from scope1038 import c,r,l,ap,br,q,hx,ROOT,put,read,sha
DOC=ROOT/"notes/1040_pre.md"
ARMS=("PG","Recombine","PG1","Recombine1","LOO","Exact","ExactI","Supervised","Uniform")
def context(m,s,a):
    assert a in ARMS
    b,w,source=agent.context(m,s,"B")
    deps=[Path(__file__),DOC,Path(agent.__file__),agent.DOC,w]
    return b,w,dict(model=m,seed=s,arm=a,files={**source["files"],**c.pins(deps)})

def dataset(tk,b,s):
    rows,meta,train=agent.encode(tk,b,True)
    ev,test,info=agent.encode(tk,b,False)
    assert len(rows)==1652 and len(ev)==7380 and train["tokens"]==info["tokens"]
    order=sorted(range(413),key=lambda i:hx(["944order",int(s),"shared",meta[i]["key"]]))
    steps=[];pad=0
    for j,i in enumerate(order):
        if j%4==0:steps.append([])
        req=meta[i];ps=rows[4*i:4*i+4]
        targets=[agent.describe(req,t)[1] for t in agent.task(req,True)]
        assert targets[0]==targets[1]!=targets[2]==targets[3]
        assert {req["methods"][k//2].index(h) for k,h in enumerate(targets)}=={req["op"]*2+req["scope"]}
        draws=[[(int(hx(["1040draw",str(s),req["key"],k,h])[:13],16)+.5)/(2**52)
             for h in range(4)] for k in range(4)]
        steps[-1].append((i,ps,req["methods"],targets,draws))
        pad+=4*max(map(len,ps))
    mid=[ev[18*i+j] for i in range(len(test)) for j in (2,3,4,5)]
    return steps,ev,mid,test,dict(practice=train,eval=info,order=hx(order),steps=len(steps),mid=hx(mid),
              common=hx(steps),pad=pad,lr=l.LR,uniforms=hx([d for step in steps for i,z,b0,y,d in step]))
def sample(p,u):
    assert p.shape==(4,46) and np.allclose(p.sum(1),1.)
    assert (u>0).all() and (u<1).all() and u.shape[0]==4
    cdf=p.cumsum(1);cdf[:,-1]=1.0
    assert (np.diff(cdf,axis=1)>=-1.e-12).all()
    return np.asarray([np.searchsorted(C,uniforms,side="right") for C,uniforms in zip(cdf,u,strict=True)])

def independent(w):
    n=w.sum()
    if not n:return np.zeros(4)
    mat=w.reshape(2,2)
    y=np.outer(mat.sum(1),mat.sum(0))/n
    for d in (0,1):assert np.allclose(y.sum(d),mat.sum(d))
    return y.ravel()

def sampled_credits(a,acts,hits,maps):
    # No gold labels or unobserved correct letters accessible inside this function.
    assert acts.shape==hits.shape and acts.shape[0]==4
    K=acts.shape[1];credits=np.zeros((4,46))
    if a=="LOO":
        assert K==4
        adv=hits-(hits.sum(1,keepdims=True)-hits)/(K-1)
        assert np.allclose(adv.sum(1),0.)
        for i in range(4):np.add.at(credits[i],acts[i],adv[i]/K)
        return credits
    rate=hits.mean(1)
    if a in ("PG","PG1"):replay=rate
    elif a in ("Recombine","Recombine1"):replay=independent(rate)
    elif a=="Uniform":replay=np.full(4,rate.mean())
    else:raise ValueError(a)
    for j in range(4):
        if replay[j]==0:continue
        if a in ("PG","PG1"):src=[j]
        elif a=="Uniform":src=range(4)
        else:src=(2*(j//2),2*(j//2)+1)
        winners=set()
        for i in src:
            for idx in acts[i][hits[i]>0]:
                if a=="Uniform":idx=maps[j//2][maps[i//2].index(int(idx))]
                winners.add(int(idx))
        assert len(winners)==1
        credits[j,winners.pop()]=replay[j]
    assert np.allclose(credits.sum(1),replay) and abs(credits.sum()-rate.sum())<1e-9
    return credits

def weights(a,example,scores):
    index,ps,maps,targets,draws=example
    z=np.asarray(scores,float)
    assert z.shape==(4,46) and np.isfinite(z).all()
    ls=z-z.max(1,keepdims=True)
    ls-=np.log(np.exp(ls).sum(1,keepdims=True));p=np.exp(ls)
    opt=p[np.arange(4),targets]
    assert a in ARMS
    if a in ("Exact","ExactI","Supervised"):
        acts=np.zeros((4,0),int);bits=np.empty((4,0))
        rate=opt
        assign=np.ones(4) if a=="Supervised" else opt if a=="Exact" else independent(opt)
        cred=np.zeros_like(p);cred[np.arange(4),targets]=assign
    else:
        acts=sample(p,np.asarray(draws)[:,:1 if a.endswith("1") else 4])
        # Local binary environment. The policy receives a bit for its own dispatch only.
        bits=(acts==np.asarray(targets)[:,None]).astype(float)
        rate=bits.mean(1)
        cred=sampled_credits(a,acts,bits,maps)
        if a!="LOO":
            assert np.isclose(cred[np.arange(4),targets].sum(),rate.sum()) and (cred>=0).all()
    return cred,acts,bits,ls,rate,opt
def evaluate_gradient(cred,ls,n):
    p=np.exp(ls)
    g=(p*cred.sum(1,keepdims=True)-cred)/n
    val=-float((cred*ls).sum()/n)
    assert np.abs(g.sum(1)).max()<1.e-12
    return val,g

def train(engine,steps,details,mid,a):
    import torch
    engine.opt=None
    opt=torch.optim.AdamW(engine.params,lr=l.LR,weight_decay=.01,fused=True)
    engine.net.train()
    vocab=torch.as_tensor(details["practice"]["tokens"],device="cuda")
    idx=torch.arange(4,device="cuda")
    bill=[];midout=None;padded=0
    for k,step in enumerate(steps):
        n=4*len(step)
        for g in opt.param_groups:g["lr"]=ap.core.adjust(k,len(steps),l.LR)
        opt.zero_grad(set_to_none=True)
        trace=[]
        for ex in step:
            i,ps,maps,target,draws=ex
            arr=np.full((4,max(map(len,ps))),engine.tok.pad_token_id,dtype=np.int64)
            for j,row in enumerate(ps):arr[j,:len(row)]=row
            padded+=arr.size
            last=torch.as_tensor([len(row)-1 for row in ps],device="cuda")
            h=engine.decoder(input_ids=torch.as_tensor(arr,device="cuda"),use_cache=False,return_dict=True).last_hidden_state
            logits=l.readout(engine,h[idx,last]).float()[:,vocab]
            logits.retain_grad()
            scores=logits.detach().tolist()
            cred,acts,hits,ls,rate,pwin=weights(a,ex,scores)
            lp=torch.nn.functional.log_softmax(logits,dim=1)
            loss=-(torch.as_tensor(cred,device="cuda",dtype=torch.float32)*lp).sum()/n
            loss.backward()
            trace.append(dict(i=i,logits=scores,action=acts.tolist(),hit=hits.tolist(),loss=float(loss.detach()),
                           grad=logits.grad.detach().tolist()))
            del h,logits,lp,loss
        norm=torch.nn.utils.clip_grad_norm_(engine.params,1.,error_if_nonfinite=True)
        opt.step()
        bill.append(dict(trace=trace,norm=float(norm),lr=opt.param_groups[0]["lr"]))
        if k==31:
            assert sum(map(len,steps[:32]))==128
            midout=agent.compute(engine,mid,details["eval"]["tokens"])
            engine.net.train()
            print("prefix checked",a,len(midout),flush=True)
    opt.zero_grad(set_to_none=True)
    engine.net.eval()
    assert midout and padded==details["pad"]
    return bill,midout

def checkbill(steps,bill,a):
    chunks=[];sampled=[];maxloss=maxgrad=0.
    for j,(step,entry) in enumerate(zip(steps,bill,strict=True)):
        n=len(step)*4
        assert np.isfinite(entry["norm"]) and entry["norm"]>=0
        assert abs(ap.core.adjust(j,len(steps),l.LR)-entry["lr"])<1.e-10
        for ex,t in zip(step,entry["trace"],strict=True):
            assert t["i"]==ex[0]
            cred,acts,bits,ls,rate,pwin=weights(a,ex,t["logits"])
            assert t["action"]==acts.tolist() and t["hit"]==bits.tolist()
            value,g=evaluate_gradient(cred,ls,n)
            observed=np.array(t["grad"],float)
            assert observed.shape==g.shape and np.isfinite(observed).all()
            assert abs(value-t["loss"])<3.e-6+abs(value)*2.e-6
            assert np.max(abs(observed-g))<3.e-7
            maxloss=max(maxloss,abs(value-t["loss"]));maxgrad=max(maxgrad,float(np.max(abs(observed-g))))
            if a=="Exact":
                gold=np.zeros_like(ls)
                gold[np.arange(4),ex[3]]=1
                assert np.max(abs(g-pwin[:,None]*(np.exp(ls)-gold)/n))<1.e-12
            chunks.append(dict(i=ex[0],attempts=acts.size,rewards=int(bits.sum()),source=rate.tolist(),
                       pwin=pwin.tolist(),recombined=independent(rate).tolist(),credit=cred.sum(1).tolist()))
            sampled.append((t["action"],t["hit"]))
    assert len(chunks)==413
    return dict(chunks=chunks,attempts=sum(t["attempts"] for t in chunks),rewards=sum(t["rewards"] for t in chunks),
           decisions=hx(sampled),first=hx(bill[0]["trace"][0]["logits"]),loss_err=maxloss,gradient_err=maxgrad)

def assets(folder):
    return {**r.assets(folder,True),**c.pins([folder/"training.json"])}
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,sig=context(m,s,a)
    assert not c.dest(1040,m,s,a).exists()
    folder=c.folder(1040,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    steps,ev,mid,test,details=dataset(q.r.CachedSize(engine.tok),b,s)
    print(m,a,details["steps"],details["pad"],flush=True)
    bill,at128=train(engine,steps,details,mid,a)
    ap.core.save(engine,folder/"adapter.safetensors")
    put(folder/"training.json",bill)
    t1=time.monotonic();print("trained",a,round(t1-t0,2),flush=True)
    out=agent.compute(engine,ev,details["eval"]["tokens"])
    put(folder/"generations.json",dict(eval=out,mid=at128))
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,hashes=assets(folder),
        seconds=time.monotonic()-t0,prep_train_mid_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)

def middle(test,values,vocab):
    # Score only the two off-diagonal pairs held at the fixed prefix.
    assert len(values)==4*len(test)
    out=[]
    for i,req in enumerate(test):
        cases=agent.task(req,False)
        scores=[]
        for j,k in enumerate((2,3,4,5)):
            t=cases[k]
            assert t[0]=="Ord" and t[1]!=t[2]
            workspace,goal,shown=agent.describe(req,t)
            log,peak,free,total=values[4*i+j]
            assert len(log)==len(vocab)==46 and np.isfinite(log+[peak,total]).all()
            assert max(log)<=peak<=total+1e-6 and type(free)==int and free>=0
            if free in vocab:assert log[vocab.index(free)]==peak
            assert 0<math.fsum(math.exp(x-total) for x in log)<=1.00001
            pick=int(np.argmax(log));op,ws=divmod(req["methods"][t[1]].index(pick),2)
            assert (pick==goal)==(workspace==ws and op==req["op"])
            scores.append([int(pick==goal),int(op==req["op"]),int(ws!=workspace)])
        out.append(scores)
    return out

def verify(job,m,s,a):
    b,w,sig=context(m,s,a)
    folder=c.folder(1040,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder)
    steps,ev,mid,test,details=dataset(q.r.CachedSize(c.get_tokenizer(m)),b,s)
    assert details==z["details"]
    record=checkbill(steps,read(folder/"training.json"),a)
    out=read(folder/"generations.json")
    assert set(out)=={"eval","mid"}
    data=agent.summarize(test,out["eval"],details["eval"]["tokens"],False)
    prefix=middle(test,out["mid"],details["eval"]["tokens"])
    print(m,a,np.mean(data["values"]["hit"],axis=0),record["rewards"],record["attempts"],flush=True)
    c.certify(folder,c.dest(1040,m,s,a),dict(model=m,seed=s,arm=a,details=details,eval=data,mid=prefix,record=record,
        seconds=z["seconds"],peak=z["peak"],prep_train_mid_s=z["prep_train_mid_s"]),job)

def pre(m,s="94301"):
    import torch
    b,w,sig=context(m,s,"PG")
    steps,ev,mid,test,details=dataset(q.r.CachedSize(c.get_tokenizer(m)),b,s)
    assert len(steps)==104 and len(steps[-1])==1
    rng=np.random.default_rng(10402026)
    tested=0
    for step in (steps[0],steps[-1]):
        n=len(step)*4
        for ex in step:
            _,_,maps,targets,draws=ex
            for h in range(16):
                # Force each hard success pattern, and test natural softmax sampling.
                z=rng.normal(size=(4,46))
                if h%2:z[np.arange(4),targets]+=4
                trial=z.copy()
                trial[np.arange(4),targets]=np.array([40 if (h>>j)&1 else -40 for j in range(4)])
                for x in (trial,z):
                    for a in ARMS:
                        cred,acts,hits,ls,rate,pwin=weights(a,ex,x)
                        if x is trial and acts.size:assert np.array_equal(rate,[(h>>j)&1 for j in range(4)])
                        loss,expected=evaluate_gradient(cred,ls,n)
                        t=torch.tensor(x,requires_grad=True,dtype=torch.double)
                        logp=t.log_softmax(1)
                        if a=="Exact":val=-logp.exp()[torch.arange(4),targets].sum()/n
                        elif a in ("PG","PG1","LOO"):
                            reward=hits
                            if a=="LOO":reward=hits-(hits.sum(1,keepdims=True)-hits)/3
                            val=-(logp.gather(1,torch.tensor(acts))*torch.tensor(reward)).sum()/(n*hits.shape[1])
                        else:val=-(logp*torch.tensor(cred)).sum()/n
                        val.backward()
                        if a!="Exact":assert abs(val.item()-loss)<1.e-9
                        assert np.max(abs(t.grad.numpy()-expected))<1.e-9
                        tested+=1
    print(m,"passed",len(steps),tested,"gradients",details["pad"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])

