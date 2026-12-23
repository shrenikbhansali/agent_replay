"""Recompute selected paper results from compact per-trial outcomes. Python 3.9+ and NumPy."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
from pathlib import Path
import hashlib
import itertools
import numpy as np

HERE=Path(__file__).resolve().parent
PATH=HERE/"outcomes.npz"
SHA="8a0ffe73db62249149e1f3ce5dc8fb33c4555105b340d9f9138c52d9fb3c5372"
CONFLICT=[1,2,5,6]
MATCH=[0,3,4,7]
def bit(x,i):
    return ((x>>i)&1).astype(float)

def estimate(label,y,expected=None):
    value=float(np.mean(y)*100)
    print(f"  {label:44} {value:9.4f}")
    if expected is not None:assert abs(value-expected)<.0051,(label,value,expected)
    return value

def intervals(y,unit,seed,labels):
    # Input is (contrast, fit, test item). All fits share the same evaluation items.
    means=np.asarray(y,dtype=float).mean(axis=1)*100
    _,idx=np.unique(unit,return_inverse=True)
    groups=(np.arange(idx.max()+1)==idx[:,None]).astype(float)
    g=groups.shape[1]
    w=np.random.default_rng(seed).multinomial(g,np.ones(g)/g,size=10000)
    # A dialogue contributes its own number of turns each time it is drawn.
    samples=((means@ groups)@w.T)/(w@ groups.sum(0))
    endpoints=np.quantile(samples,[.025,.975],axis=1).T
    assert len(labels)==len(means)
    for name,v,bounds in zip(labels,means,endpoints):
        print(f"  {name:44} {v.mean():9.4f}    [{bounds[0]:8.4f}, {bounds[1]:8.4f}]")
    return np.column_stack([means.mean(1),endpoints])

def check(got,expected):
    assert np.allclose(got,expected,rtol=0,atol=.00006),(got,expected)

def assignments(z):
    print("Approved presentations")
    for domain,expected in (("G",[0,1,103]),("D",[0,53])):
        have=z[domain+"_support"]
        weights=z[domain+"_choice"]
        assert np.isin(have,[0,1]).all() and np.isin(weights,[0,1]).all()
        four=int(np.all(have,1).sum())
        assert four==(229 if domain=="G" else 114)
        keep=np.array([[1,0,0,1],[0,1,1,0]])[weights]
        assert np.all(keep<=have[None,:,:])
        assert (keep.reshape(*weights.shape,2,2).sum(-2)==1).all()
        assert (keep.reshape(*weights.shape,2,2).sum(-1)==1).all()
        assert np.array_equal(weights.sum(1),expected)
        print(f"  {len(have)} questions, {four} with four approvals, crossed counts {expected}")
    assert z["G_index"][71]==107 and z["G_choice"][1,71]
    # For each edit, both complementary halves have the same 8 three-bit projections.
    arrangements=z["training"]
    for q in range(64):
        for h in range(3):
            rows=[(a,b,c,d) for a,b,c,d in itertools.product(range(2),repeat=4)
                  if c^d==arrangements[h,q,2*a+b]]
            assert len(rows)==8
            for col in range(4):
                assert len({x[:col]+x[col+1:] for x in rows})==8
            assert len({sum(x)%2 for x in rows})==1
            if h<2:assert all(sum(x)%2==h for x in rows)
    assert arrangements[2,:,0].sum()==32
    print("  All 64 edits preserve every three-field count under all three policies.")

def maps(z):
    print("\nMap execution, percentages and paired differences in points")
    x=z["G_tests"]
    assert x.shape==(7,3,200,8)
    hit,other,valid,copy,visible,exact=(bit(x,k) for k in range(6))
    assert np.all(exact<=hit) and np.all(hit+other<=visible) and np.all(visible<=valid)
    assert valid.sum()==33002
    success=hit.min(-1)
    extra=success*bit(z["G_alias"],0).min(-1)
    for i,name in enumerate(("Agree","One","Coin")):
        estimate(name+" matching clients",hit[:,i,:,MATCH])
        estimate(name+" on conflicts",np.take(hit[:,i],CONFLICT,axis=-1))
        estimate(name+" opposite on conflicts",np.take(other[:,i],CONFLICT,axis=-1),[50,None,0.04][i])
        estimate(name+" all eight",success[:,i])
        estimate(name+" all sixteen",extra[:,i])
    copied=copy[...,CONFLICT].mean(-1)
    results=intervals([success[:,2]-success[:,0],copied[:,0]-copied[:,1]],z["G_group"],11062026,
                      ["Coin minus Agree, all eight","Agree minus One, copying on conflicts"])
    check(results,[[68.64286,66.92857,70.35714],[36.85714,35.78527,37.92857]])
    # Translating the previous request into the current protocol gives existing matching prompts.
    estimate("Agree with known input conversion",hit[:,0][:,:,MATCH].min(-1),99.71)
    opt=z["optimizer"]
    assert np.array_equal(opt[:,[2,5]],x[:,:2])
    flags=bit(opt,0).min(-1)
    copies=bit(opt,3)[...,CONFLICT].mean(-1)
    print("\nHold the step-18 Agree weights fixed and move the AdamW moments")
    results=intervals([copies[:,3]-copies[:,2],flags[:,3]-flags[:,2]],z["G_group"],11192026,
                      ["Change in copying on conflicts","Change in all eight"])
    check(results,[[-36.39286,-37.46429,-35.28527],[26,23.64286,28.35714]])

def dialogues(z):
    print("\nDialogue execution, Coin minus Agree in points")
    x=z["D_tests"]
    assert x.shape==(7,2,730) and len(np.unique(z["D_group"]))==320
    hit,valid,other,translated=(bit(x,k) for k in range(4))
    assert np.all(hit<=valid) and np.all(valid+other<=1)
    data=[hit,other,valid-hit,translated]
    out=intervals([y[:,1]-y[:,0] for y in data],z["D_group"],11062026,
                  ["First call correct","Use of competing method names","Legal error","Correct following translation"])
    check(out,[[34.36399,31.88595,36.90313],[-39.47162,-41.86994,-37.15485],
               [17.37769,15.44183,19.34605],[-4.83366,-6.50564,-3.11153]])

def census(z):
    print("\nOne change, with other choices held fixed")
    for j,name,ref in zip(range(3),("Lower copying on conflicts","Higher accuracy on conflicts","Change in validity overall"),(38.90,25.47,-3.69)):
        estimate("24 x 7 fit mean, "+name,z["sample"][:,:,j]/100,ref)
    estimate("24 x 7, change in validity on conflicts",z["sample"][:,:,4]/100,-7.37)
    estimate("24 x 7, change in all eight",z["sample"][:,:,3]/100,18.61)
    table=z["census"]
    assert len(table)==228 and 107 not in table[:,0]
    assert set(table[:,0].astype(int))|{107}==set(z["G_index"][np.all(z["G_support"],1)])
    agreement=bit(z["G_tests"][1,0],3)[:,CONFLICT].mean()*100
    drop=agreement-table[:,3]
    assert np.count_nonzero(drop>=10)==200 and np.count_nonzero(drop<=-10)==9
    print("  Granite, 200 of 228 reduce copying by at least ten points, 9 increase it.")
    i,j=np.triu_indices(len(table),1)
    ok=table[i,1]==table[j,1]
    i,j=i[ok],j[ok]
    assert len(i)==311
    diff=table[i,6]-table[j,6]
    estimate("Mean absolute difference on all eight",np.abs(diff)/100,19.71)
    steps=[table[table[:,1]==s] for s in np.unique(table[:,1]) if (table[:,1]==s).sum()>1]
    assert len(steps)==62
    estimate("Uniform choice within each step",[a[:,6].mean()/100 for a in steps],42.51)
    for col,name,rate,selected in ((7,"Excess loss",64.79,50.27),(8,"X3",72.83,53.34),(9,"First token",75.72,53.49)):
        concordance=(1+np.sign(diff)*np.sign(table[i,col]-table[j,col]))/2
        estimate(name+" concordance over 311 pairs",concordance,rate)
        picks=[a[np.lexsort((a[:,0],-a[:,col]))[0],6]/100 for a in steps]
        estimate(name+" choice within each step",picks,selected)

def transfer(z):
    # Presentation axis FF / FR / RF / RR precedes world, current client and previous client.
    orientation=np.array([0,1,1,0])
    even=orientation[:,None]==np.tile(orientation,2)[None,:]
    assert even.sum()==16
    def directions(array):
        right=bit(array,0)
        e=right[:,0]-right[:,1]
        return e[:,:,even].mean(-1),-e[:,:,~even].mean(-1)
    print("\nWhich combinations receive credit?")
    e,o=directions(z["wording"])
    both=bit(z["wording"],0).min(axis=(3,4))
    contrast=both[:,2]-(both[:,0]+both[:,1])/2
    assert (e.mean(1)>0).all() and (o.mean(1)>0).all()
    out=intervals([(e+o)/2,contrast],z["G_group"],11382026,
                  ["Five learners, average advantage","Mixing across edits, all 32"])
    check(out,[[22.125,21.74688,22.49063],[20.5,18.25,22.7]])
    print("\nThrough a second log of successes")
    attempted=z["attempt"]
    mask=np.array([bin(int(x)).count("1")%2==0 for x in attempted])
    accept=z["approval"].astype(float)
    changed=int(np.count_nonzero(accept[:,0]!=accept[:,1]))
    assert mask.sum()==122 and changed==336
    delta=accept[:,0]-accept[:,1]
    estimate("Advantage on new attempts",(delta[:,mask].mean(1)-delta[:,~mask].mean(1))/2,22.84)
    print(f"  {changed} of {delta.size} approvals changed")
    e,o=directions(z["students"])
    estimate("Later learner on E",e,1.98)
    estimate("Later learner on O",o,22.33)
    delta=(e+o)/2
    pairs=z["pairs"]
    assert len(set(map(tuple,pairs)))==20 and (pairs[:,0]!=pairs[:,1]).all()
    across=~np.isin(pairs,[0,2,4]).all(1)
    assert across.sum()==14 and (delta.mean(1)>0).sum()==19
    out=intervals([delta],z["G_group"],11422026,["20 directed pairs"])
    estimate("14 cross-family pairs",delta[across],11.86)
    assert np.allclose(out[0],[12.15,11.88,12.42],atol=.0051)
    for col,name in enumerate(["Source","Recipient"]):
        means=[100*delta[pairs[:,col]==i].mean() for i in range(5)]
        print(f"  {name} means",*[f"{v:.3f}" for v in means])
        assert min(means)>0

if __name__=="__main__":
    if not __debug__:raise SystemExit("Run Python without -O to enable all checks.")
    assert hashlib.sha256(PATH.read_bytes()).hexdigest()==SHA
    with np.load(PATH,allow_pickle=False) as z:
        assignments(z)
        maps(z)
        dialogues(z)
        census(z)
        transfer(z)
    print("\nSelected outcome, pairing and interval checks passed.")

