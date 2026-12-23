"""Independent compensated reductions for diagnostics. Original weights and batch hashes must match exactly."""
import os,sys,sqlite3,math,copy
from pathlib import Path
import numpy as np
from balance1034 import c,l,q,r,read,context,prep,test

def validate(new,saved,src):
    vals={}
    x,y=copy.deepcopy(new),copy.deepcopy(saved)
    names=("loss_delta","max_step_loss_delta")
    for k in names:vals[k]=[t["exposure"].pop(k) for t in (x,y)]
    # This still compares every coefficient, every step loss, every field including the 64-bit
    # weight digest, all physical rows and evaluation hashes. Only the two scalars above are out.
    assert x==y,([(k,str(x[k])[:50]) for k in x if x[k]!=y[k]], [k for k in x["exposure"] if x["exposure"][k]!=y["exposure"][k]])
    exp=x["exposure"]
    delta=exp["coeff"];loss=src["loss"]
    assert len(loss)==len(delta)
    # Each step objective is a mean with the original number of approvals as denominator.
    # Use the *training-order* weights from the sealed profile, not the raw grade order.
    return vals

def certify_deltas(b,book,source,src,m,s,tk,details,values):
    from balance1034 import r0
    _,items,_=r0.design(tk,b,book,source,m,s)
    loss=src["loss"];coeff=details["exposure"]["coeff"]
    assert len(items)==len(coeff)==len(loss)
    tau=[]
    for j in range(0,len(items),4):
        n=sum(sum(y) for x,y,t in items[j:j+4])
        raw=math.fsum(d*math.fsum([a,-b0,-c0,e]) for d,(a,b0,c0,e) in zip(coeff[j:j+4],loss[j:j+4],strict=True))
        assert n>0
        tau.append(raw/n)
    reference={"loss_delta":math.fsum(tau)/len(tau),"max_step_loss_delta":max(map(abs,tau))}
    for k,truth in reference.items():
        assert math.isfinite(truth)
        assert all(abs(v-truth)<1.e-12 for v in values[k])
    return dict(measured=values,independent=reference,max_abs=max(abs(v-reference[k]) for k,vs in values.items() for v in vs),
                exact_training_and_eval=True)
def verify(job,m,s,a):
    b,w,book,source,src,sig=context(m,s,a)
    folder=c.folder(1034,m,s,a,job)
    z=read(folder/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==r.assets(folder,True)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ev,info,details=prep(tk,b,book,source,src,m,s,a)
    saved=z["details"]
    # Exact equality for every field except two scalar reductions of an unchanged coefficient array.
    independent=validate(details,saved,src)
    independent=certify_deltas(b,book,source,src,m,s,tk,details,independent)
    print("compensated",independent,flush=True)
    details=saved
    l.checkbill(z["bill"],rows)
    y=read(folder/"generations.json")
    assert set(y)==set(ev)
    g=test.grade(tk,y,b,info)
    result=dict(model=m,seed=s,arm=a,details=details,cost=l.summarize(rows),seconds=z["seconds"],
             prep_train_s=z["prep_train_s"],padded=z["bill"]["padded"],peak=z["peak"],grades=g,
             inputs=sum(sum(map(len,w0)) for w0 in ev.values()),outputs=sum(sum(map(len,w0)) for w0 in y.values()))
    print(a,{k:round(np.mean(v)*100,2) for k,v in g.items()},flush=True)
    c.certify(folder,c.dest(1034,m,s,a),result,job,dict(independent=independent,verifier=c.pins([Path(__file__)])))


if __name__=="__main__":verify(*sys.argv[1:])
