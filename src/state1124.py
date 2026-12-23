"""State transfer at the sole change of prompt credit in a verified dialogue run."""
import os,sys,time,sqlite3,copy
from pathlib import Path
import turn1123 as single
import adam1119 as cut
import report1107 as prev
from turn1123 import S,c,l,sha,read,hx,put,q,st,ROOT,color,f,br
from adam1119 import t,ap
HERE=Path(__file__).resolve()
DOC=single.FOLLOW
ARMS=("AL","LA")

def context(m,s,a):
    assert s==S and a in ARMS
    z,data,w,sig,texts,base,reference=single.context(m,s,"Large")
    pins=sig["files"].copy()
    large=st.check(1123,m,s,"Large",pins)
    pr=read(c.dest(1123,m,s,"Large")/"checked.json")
    out=c.folder(1123,m,s,"Large",pr["gpu"]);seal=read(out/"sealed.json")
    assert pr["sealed"]==sha(out/"sealed.json") and seal["sig"]==sig and seal["hashes"]==single.assets(out)
    assert large["steps"]==seal["steps"] and large["trained"]==seal["trained"]
    assert sig["choice"]["step"]==large["details"]["step"]
    old=c.folder(1106,m,s,"D_Min",sig["ancestor"])/"adapter.safetensors"
    assert sha(old)==read(single.CONTROL)["checks"][m]["arms"]["Min"]["adapter"]
    pins.update(c.pins([HERE,DOC,cut.HERE,cut.DOC,t.HERE,t.DOC,t.b.HERE,t.b.DOC,prev.HERE,out/"sealed.json",old]))
    pins.update(seal["hashes"])
    new=dict(model=m,seed=s,arm=a,files=pins,choice=sig["choice"],left=sig["ancestor"],right=pr["gpu"])
    target={"A":prev.digest(old),"L":large["trained"]}
    return (z,data,w,sig,texts,base),new,{"A":reference,"L":seal},target

def prepare(tk,ctx,prior):
    z,data,w,sig,texts,base=ctx
    large,small,tests,meta=single.prepare(tk,z,data,sig,texts,base)
    batches={"A":small,"L":large}
    for k,v in batches.items():assert hx(v)==prior[k]["steps"]
    assert meta==prior["L"]["details"] and meta["step"]==sig["choice"]["step"]
    return batches,tests,meta

def step(r,opt,batch,j):
    import torch
    n=sum(w for _,_,_,w in batch);assert n>0
    for g in opt.param_groups:g["lr"]=ap.core.adjust(j,41,l.LR)
    opt.zero_grad(set_to_none=True)
    total=torch.zeros((),device="cuda");padded=0
    data=[(i,p,a) for i,(k,p,a,w) in enumerate(batch)]
    for micro in ap.core.stepsizes(sorted(data,key=lambda x:len(x[1])+len(x[2])),tokens=r.budget):
        ids,target,owner,pos=ap.core.pack(r.tok,micro)
        padded+=int(ids.numel())
        hidden=r.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
        logits=l.readout(r,hidden[owner,pos])
        losses=torch.nn.functional.cross_entropy(logits.float(),target,reduction="none")
        weights=torch.tensor([batch[i][3]/len(a) for i,p,a in micro],device="cuda",dtype=torch.float32)[owner]
        loss=(losses*weights).sum()/n
        loss.backward();total+=loss.detach()
        del ids,hidden,logits,losses,loss,weights
    norm=torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True)
    opt.step()
    return [round(float(total),8),round(float(norm),7),padded]

def compare(arm,trace,prior,target,batches):
    w,m=arm
    times=trace["checkpoints"];mix=trace["mix"]
    j=trace["step"]
    assert times["A"]["moments"]["n"]==times["L"]["moments"]["n"]==j
    assert times["A"]["moments"]["groups"]==times["L"]["moments"]["groups"]
    assert mix==dict(weights=times[w]["weights"],moments=times[m]["moments"])
    assert trace["control"]["weights"]==target[w]
    assert trace["control"]["moments"]["n"]==trace["final"]["moments"]["n"]==41
    assert trace["baseline"]==prior[w]["bill"]
    for key in ("loss","grad"):
        assert trace["bill"][key][:j+1]==prior[w]["bill"][key][:j+1]
        for u in "AL":assert trace["prefix"][u][key]==prior[u]["bill"][key][:j]
    l.checkbill(trace["bill"],batches[w])
    assert trace["bill"]["padded"]==trace["baseline"]["padded"]

def execute(r,batches,a,change,prior,target):
    import torch
    opt=torch.optim.AdamW(r.params,lr=l.LR,weight_decay=.01,fused=True)
    r.net.train();r.opt=None
    w,m=a
    first=[step(r,opt,batches["A"][j],j) for j in range(change-1)]
    initial=t.snapshot(r,opt)
    holders={};ids={};prefix={};records={}
    for label in "AL":
        t.restore(r,opt,(initial[0],copy.deepcopy(initial[1])))
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            records[label]=first+[step(r,opt,batches[label][change-1],change-1)]
            opt.zero_grad(set_to_none=True)
            holders[label]=t.snapshot(r,opt);ids[label]=cut.identity(r,opt)
            prefix[label]=cut.bill(batches[label][:change],records[label])
    del initial
    trace=dict(step=change,prefix=prefix,checkpoints=ids)
    for control in (True,False):
        code=w+w if control else a
        mix=cut.transfer(r,opt,holders,ids,code)
        stats=list(records[w])
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            for j in range(change,41):
                stats.append(step(r,opt,batches[w][j],j))
            opt.zero_grad(set_to_none=True)
            end=cut.identity(r,opt);bill=cut.bill(batches[w],stats)
            print(code,end["weights"],bill["loss"][-1],flush=True)
            if control:
                assert end["weights"]==target[w] and bill==prior[w]["bill"]
                trace.update(control=end,baseline=bill)
            else:trace.update(final=end,bill=bill,mix=mix)
    r.net.eval()
    compare(a,trace,prior,target,batches)
    return trace

def run(m,s,a):
    import torch
    tic=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    ctx,sig,prior,target=context(m,s,a)
    assert not c.dest(1124,m,s,a).exists()
    out=c.folder(1124,m,s,a,job);out.mkdir(exist_ok=False)
    r=br.init(m,s,out,ctx[2])
    initial=color.initial(r);assert initial==prior["A"]["initial"]==prior["L"]["initial"]
    batches,tests,details=prepare(q.r.CachedSize(r.tok),ctx,prior)
    start=time.monotonic();training=execute(r,batches,a,details["step"],prior,target);finish=time.monotonic()
    raw=single.generate(r,tests[0])
    assert color.initial(r)==training["final"]["weights"]
    put(out/"generations.json",raw)
    assert sig==context(m,s,a)[1]
    put(out/"sealed.json",dict(job=job,sig=sig,hashes=single.assets(out),initial=initial,training=training,
           seconds=time.monotonic()-tic,train=finish-start,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    ctx,sig,prior,target=context(m,s,a)
    out=c.folder(1124,m,s,a,job);seal=read(out/"sealed.json")
    assert seal["sig"]==sig and seal["job"]==job and seal["hashes"]==single.assets(out)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    batches,tests,meta=prepare(tk,ctx,prior)
    trace=seal["training"]
    assert trace["step"]==meta["step"] and seal["initial"]==prior["A"]["initial"]==prior["L"]["initial"]
    compare(a,trace,prior,target,batches)
    raw=read(out/"generations.json")
    grades=f.assess_dialogue(tk,raw,ctx[1][0],tests[1])
    c.certify(out,c.dest(1124,m,s,a),dict(model=m,seed=s,arm=a,grades=grades,training=hx(trace),
        checkpoints=trace["checkpoints"],trained=trace["final"]["weights"],details=meta,seconds=seal["seconds"]),job)
def pre(m):
    tk=q.r.CachedSize(c.get_tokenizer(m))
    ctx,sig,prior,target=context(m,S,"AL")
    batches,tests,meta=prepare(tk,ctx,prior)
    assert target["A"]!=target["L"]
    for k in "AL":
        assert prior[k]["steps"]==hx(batches[k])
        l.checkbill(prior[k]["bill"],batches[k])
    assert prior["A"]["initial"]==prior["L"]["initial"]
    print("passed",m,meta["step"],meta["turn"],sum(meta["same"]),target,flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])

