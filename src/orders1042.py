"""Change workspace meaning and source order while replaying a literal success."""
import os,sys,time,json,itertools,math
from pathlib import Path
from collections import Counter
import numpy as np
import layout1041 as layout
import scope1038 as agent
import learn1032 as prior
from scope1038 import c,ROOT,q,r,l,read,sha,hx,put,ap,br

DOC=ROOT/"notes/1042_pre.md"
ARMS=("Keep","Full","Aligned","Cross","Rename","Positions")
CELLS=list(itertools.product(range(2),repeat=3))

def context(m,s,a):
    assert a in ARMS
    b,w,sig=agent.context(m,s,"B")
    folder,proof=agent.earlier.w10.previous(1038,m,s,"B",sig,False)
    dep=[Path(__file__),DOC,Path(agent.__file__),agent.DOC,Path(layout.__file__),layout.DOC,
         Path(prior.__file__),Path(agent.earlier.w10.__file__),w,*proof]
    return b,w,folder,dict(model=m,seed=s,arm=a,files={**sig["files"],**c.pins(dep)})

def parse(text,req,target,shown,n,p,m):
    top,prev,menu,tail=text.split("\n\n",3)
    assert top==agent.TASK and tail.startswith("Dialogue:\n")
    old=prev.splitlines()
    assert old[0]=="Previous directory:" and old[3]=="Last successful code: "+agent.ABC[shown] and len(old)==4
    oldnames,oldlists=zip(*(line.split(": ") for line in old[1:3]),strict=True)
    assert sorted(oldnames)==sorted(agent.SCOPE)
    assert sorted("".join("".join(x.split()) for x in oldlists))==sorted(agent.ABC)
    j,=[j for j,seq in enumerate(oldlists) if agent.ABC[shown] in seq.split()]
    route=oldnames[j]
    now=menu.splitlines()
    title="CURRENT operations. Columns are "
    prefix,ops=now[0].split(" | operation:")
    assert not ops and prefix.startswith(title) and len(now)==24
    names=[x.removesuffix(" code") for x in prefix[len(title):].split(" | ")]
    assert sorted(names)==sorted(agent.SCOPE)
    t=names.index(route)
    codes=[line.split(" | ",2)[:2] for line in now[1:]]
    assert sorted(sum(codes,[]))==sorted(agent.ABC)
    assert codes[req["op"]][t]==agent.ABC[target]
    assert (route,j,t)==(agent.SCOPE[req["scope"]^n],req["scope"]^p,req["scope"]^m)
    return (top,prev,menu,tail,route,[x.split(" | ",2)[2] for x in now[1:]])

def keep(a,n,p,m):
    return {"Keep":not(n or p or m),"Rename":not(p or m),"Full":True,"Positions":not n,
            "Aligned":p==m,"Cross":p!=m}[a]

def weights(a):
    raw=[int(keep(a,*v)) for v in CELLS]
    assert len(raw)==8 and sum(raw)>0 and 8%sum(raw)==0
    return [t/sum(raw) for t in raw]

def dataset(tk,b,folder,m,s):
    rows,meta,info=agent.encode(tk,b,True)
    same,prompts=agent.make(b,True)
    assert same==meta
    parent=read(c.dest(1038,m,s,"B")/"summary.json")
    assert parent["details"]["practice"]==info
    data=agent.summarize(meta,read(folder/"generations.json")["practice"],info["tokens"],True)
    assert json.loads(json.dumps(data))==parent["practice"]
    hit=data["values"]["hit"];choices=data["values"]["choice"]
    keys=sorted([i for i,y in enumerate(hit) if sum(y)],key=lambda i:hx(["944order",int(s),"shared",meta[i]["key"]]))
    assert len(hit)==413 and len(keys)>0 and len(set(keys))==len(keys)
    prompts8=[];logs=[];proof=[]
    for i in keys:
        req=meta[i]
        j=min((k for k in range(4) if hit[i][k]),key=lambda k:hx(["1042success",int(s),req["key"],k]))
        src=prompts[4*i+j];target=choices[i][j]
        assert type(target)==int
        ws,y,shown=agent.describe(req,agent.task(req,True)[j])
        assert y==target and ws==req["scope"]
        views=[layout.change(src,old=p,current=k,rename=n) for n,p,k in CELLS]
        parsed=[parse(t,req,y,shown,*u) for t,u in zip(views,CELLS,strict=True)]
        assert all(t[0]==parsed[0][0] and t[3]==parsed[0][3] and t[5]==parsed[0][5] for t in parsed)
        assert views[0]==src and len(set(views))==8
        proofs=[]
        for a in ("Aligned","Cross"):
            subset=[p0 for p0,w in zip(parsed,weights(a),strict=True) if w]
            assert len(subset)==4
            proofs.append([sorted(t[u] for t in subset) for u in (1,2,4)])
        assert proofs[0]==proofs[1]
        proof.append(hx(proofs[0]))
        logs.append([i,j,target,ws,shown])
        prompts8.extend(views)
    enc=l.inputs(tk,prompts8)
    assert len(enc)==8*len(keys) and max(map(len,enc))*4<=12288
    examples=[];tokproof=[]
    for pos,(i,j,y,ws,shown) in enumerate(logs):
        group=enc[8*pos:8*(pos+1)]
        assert group[0]==rows[4*i+j]
        def tokens(a):
            return Counter(t for row,w in zip(group,weights(a),strict=True) if w for t in row)
        left,right=tokens("Aligned"),tokens("Cross")
        assert left==right
        tokproof.append(hx(sorted(left.items())))
        examples.append((i,group,y,ws))
    idx=0
    for k in sorted(set([idx,len(examples)-1,*range(min(8,len(examples)))])):
        _,group,y,_=examples[k]
        for j,row in enumerate(group):
            full=l.chat(tk,prompts8[8*k+j])+agent.ABC[y]
            assert tk.encode(full,add_special_tokens=False)==row+[info["tokens"][y]]
    ev,test,eval_info=layout.encode(tk,b)
    assert info["tokens"]==eval_info["tokens"] and len(ev)==6560
    return examples,ev,test,dict(practice=info,eval=eval_info,n=len(keys),approvals=int(sum(map(sum,hit))),
        sources=logs,sourcehash=hx(logs),sourceproof=hx(proof),tokenproof=hx(tokproof),rows=hx(enc),
        inp=sum(map(len,enc)),pad=4*sum(max(map(len,enc[j:j+4])) for j in range(0,len(enc),4)),
        target=hx([info["tokens"][y] for i,j,y,ws,h in logs]))

def prep(examples,a,info):
    w=weights(a)
    steps=[examples[k:k+4] for k in range(0,len(examples),4)]
    assert len(steps)>1 and sum(w)==1 and len(examples)==info["n"]
    mass=[0.]*4;cost=0.
    for i,rows,y,ws in examples:
        for wt,(n,p,m),row in zip(w,CELLS,rows,strict=True):
            mass[0]+=wt*(ws^n)
            mass[1]+=wt*(ws^p)
            mass[2]+=wt*(ws^m)
            mass[3]+=wt*(p==m)
            cost+=wt*len(row)
    return steps,dict(**info,w=w,steps=len(steps),positive=sum(int(v>0) for v in w)*len(examples),
                       fractions=[t/len(examples) for t in mass],weighted_inp=cost)

def train(engine,steps,details):
    import torch
    engine.opt=None
    opt=torch.optim.AdamW(engine.params,lr=l.LR,weight_decay=.01,fused=True)
    engine.net.train()
    vocab=torch.as_tensor(details["practice"]["tokens"],device="cuda")
    w=torch.as_tensor(details["w"],device="cuda",dtype=torch.float32)
    idx=torch.arange(4,device="cuda")
    bill=[];pad=0
    for k,step in enumerate(steps):
        for g in opt.param_groups:g["lr"]=ap.core.adjust(k,len(steps),l.LR)
        opt.zero_grad(set_to_none=True)
        hist=[];losses=[]
        for i,rows,target,ws in step:
            for q0 in (0,4):
                ps=rows[q0:q0+4]
                arr=np.full((4,max(map(len,ps))),engine.tok.pad_token_id,dtype=np.int64)
                for j,row in enumerate(ps):arr[j,:len(row)]=row
                pad+=arr.size
                last=torch.as_tensor([len(row)-1 for row in ps],device="cuda")
                h=engine.decoder(input_ids=torch.as_tensor(arr,device="cuda"),use_cache=False,return_dict=True).last_hidden_state
                logits=l.readout(engine,h[idx,last]).float()[:,vocab]
                ce=-torch.nn.functional.log_softmax(logits,dim=1)[:,target]
                loss=(ce*w[q0:q0+4]).sum()/len(step)
                loss.backward()
                hist.append(logits.detach())
                losses.append(loss.detach())
                del h,logits,ce,loss
        norm=torch.nn.utils.clip_grad_norm_(engine.params,1.,error_if_nonfinite=True)
        opt.step()
        bill.append(dict(logits=torch.stack(hist).tolist(),ids=[t[0] for t in step],
                    loss=torch.stack(losses).tolist(),grad=float(norm),lr=opt.param_groups[0]["lr"]))
    opt.zero_grad(set_to_none=True)
    engine.net.eval()
    assert pad==details["pad"]
    return bill

def cost(x,w,y):
    x=np.asarray(x,dtype=np.float64)
    assert x.shape==(4,46) and np.isfinite(x).all()
    z=x-x.max(1,keepdims=True)
    loss=np.log(np.exp(z).sum(1))-z[:,y]
    return float(loss@np.asarray(w,float))

def checkbill(steps,details,bill):
    losses=[]
    for n,(step,block) in enumerate(zip(steps,bill,strict=True)):
        assert block["ids"]==[t[0] for t in step]
        assert np.isfinite(block["grad"]) and block["grad"]>=0
        assert abs(block["lr"]-ap.core.adjust(n,len(steps),l.LR))<1e-10
        assert len(block["logits"])==len(block["loss"])==2*len(step)
        total=0.
        for j,(scores,stored) in enumerate(zip(block["logits"],block["loss"],strict=True)):
            i,rows,target,ws=step[j//2];q0=4*(j%2)
            x=cost(scores,details["w"][q0:q0+4],target)/len(step)
            assert abs(x-stored)<3e-5+abs(stored)*1.e-5,(n,j,x,stored)
            total+=x
        losses.append(total)
    return float(np.mean(losses))

def assets(folder):return prior.assets(folder)
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,parent,sig=context(m,s,a)
    assert not c.dest(1042,m,s,a).exists()
    folder=c.folder(1042,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    examples,ev,test,info=dataset(q.r.CachedSize(engine.tok),b,parent,m,s)
    steps,details=prep(examples,a,info)
    print(m,a,details["n"],details["positive"],details["fractions"],flush=True)
    bill=train(engine,steps,details)
    ap.core.save(engine,folder/"adapter.safetensors")
    put(folder/"training.json",bill)
    t1=time.monotonic();print("trained",a,round(t1-t0,2),flush=True)
    out=agent.compute(engine,ev,info["eval"]["tokens"])
    put(folder/"generations.json",dict(eval=out))
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,hashes=assets(folder),
        seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,w,parent,sig=context(m,s,a)
    folder=c.folder(1042,m,s,a,job);z=read(folder/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==assets(folder)
    examples,ev,test,info=dataset(q.r.CachedSize(c.get_tokenizer(m)),b,parent,m,s)
    steps,details=prep(examples,a,info)
    assert details==z["details"]
    loss=checkbill(steps,details,read(folder/"training.json"))
    out=read(folder/"generations.json")
    assert set(out)=={"eval"}
    data=layout.summarize(test,out["eval"],info["eval"]["tokens"])
    print(m,a,np.mean(data["values"]["hit"],axis=0),loss,flush=True)
    c.certify(folder,c.dest(1042,m,s,a),dict(model=m,seed=s,arm=a,details=details,eval=data,
        seconds=z["seconds"],peak=z["peak"],prep_train_s=z["prep_train_s"],loss=loss),job)

def pre(m,s="94301"):
    b,w,parent,sig=context(m,s,"Keep")
    examples,ev,test,info=dataset(q.r.CachedSize(c.get_tokenizer(m)),b,parent,m,s)
    assert len(ev)==6560
    layout.simulate(test,info["eval"])
    bills={}
    for a in ARMS:
        steps,d=prep(examples,a,info)
        bills[a]=d
        zeros=np.zeros((4,46))
        v=sum(cost(zeros,d["w"][i:i+4],0) for i in (0,4))
        assert abs(v-math.log(46))<1.e-10
        assert len(ap.core.__file__)>0 and np.isfinite(ap.core.adjust(1,len(steps),l.LR))
        print(m,a,d["n"],d["positive"],d["fractions"],d["inp"],d["pad"],flush=True)
    for a in ("Aligned","Cross","Full"):assert bills[a]["fractions"][:3]==[.5]*3
    assert bills["Aligned"]["fractions"][3]==1 and bills["Cross"]["fractions"][3]==0
    assert bills["Aligned"]["weighted_inp"]==bills["Cross"]["weighted_inp"]
    print(m,"passed",flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
