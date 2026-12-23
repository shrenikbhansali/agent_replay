"""Estimate one-time MultiWOZ migrations solely from sorted interface text."""
import os,sys,time,re,sqlite3,itertools,difflib,functools
from pathlib import Path
from collections import Counter
import numpy as np
import judge955 as j
import parent991 as agent
from parent991 import r,c,br,ROOT,hx,read,put,l,sha
DOC=ROOT/"notes/1004_pre.md"
ABC="ABCDEFGHIJ"
POLICIES=("Sorted","Lex","Single","Forward","Sym")
def public():
    return [r.menu(i) for i in range(2)]
def parse(menu):
    header,*lines=menu.splitlines()
    assert header=="Available methods (? marks optional fields):" and lines==sorted(lines)
    fields={}
    for line in lines:
        name,items=line[:-1].split("(")
        assert line[-1]==")" and re.fullmatch("[A-Za-z]+\\.[A-Za-z]+",name)
        s=name.split(".")[0];assert s not in fields
        words=items.split(", ")
        keys=[k[:-1] for k in words]
        assert all(w.endswith("?") for w in words) and keys==sorted(set(keys))
        fields[s]=(name,keys,line)
    return fields
def tasks(menus):
    spec=[parse(menu) for menu in menus]
    assert [sorted(x) for x in spec]==[sorted(spec[0])]*2
    queries=[];labels=[]
    for i in range(2):
        old,new=spec[i],spec[1-i]
        for service in old:
            prior=old[service];now=new[service]
            assert len(prior[1])==len(now[1]) and not set(prior[1])&set(now[1])
            start=("A search API has been renamed. Each field still has the same meaning. "
                   "A question mark marks an optional argument. The two methods are:\n\n"
                   "Earlier: "+prior[2]+"\nCurrent: "+now[2]+"\n\n")
            for name in prior[1]:
                choices=now[1];n=len(choices)
                assert 2<=n<=len(ABC)
                for rot in range(n):
                    names=choices[rot:]+choices[:rot]
                    options="\n".join(f"{k}. {z}" for k,z in zip(ABC[:n],names,strict=True))
                    msg=start+f"Which current argument means the same as the earlier argument '{name}'?\n"+options
                    msg+="\nRespond with ONLY the letter of the best option."
                    queries.append([dict(role="system",content="You compare API documentation. Follow the requested format exactly."),
                        dict(role="user",content=msg)])
                    labels.append([i,service,name,rot,names])
    assert len(queries)==len(labels)==420
    return queries,labels
def encode(tk,queries):
    ids=l.inputs(tk,queries);assert max(map(len,ids))<=4096
    letters=[]
    for a in ABC:
        possibilities=[]
        for token in (a," "+a):
            enc=c.encode(tk,token)
            if len(enc)==1 and c.decoded(tk,enc).strip()==a:possibilities.append(enc[0])
        letters.append(sorted(set(possibilities)))
    if len(set(map(len,letters)))>1:
        letters=[c.encode(tk,a) for a in ABC]
        assert all(len(row)==1 for row in letters)
    assert min(map(len,letters))>=1 and len(set(itertools.chain(*letters)))==sum(map(len,letters))
    return ids,letters

def permute(matrix):
    n=len(matrix)
    assert np.shape(matrix)==(n,n) and n<=10 and np.isfinite(matrix).all()
    @functools.lru_cache(None)
    def search(mask):
        t=mask.bit_count()
        if t==n:return 0.,()
        best=None
        for j in range(n):
            if mask&(1<<j):continue
            score,rest=search(mask|(1<<j))
            record=float(matrix[t][j])+score,(j,)+rest
            if best is None or record[0]>best[0]:best=record
        return best
    return search(0)[1]
def solve(menus,labels,scores):
    a,b=map(parse,menus)
    values={};mats={}
    assert np.shape(scores)==(420,10) and np.isfinite(scores).all()
    for (i,s,f,rot,order),row in zip(labels,scores,strict=True):
        for k,v in zip(order,row[:len(order)],strict=True):
            values.setdefault((i,s,f,k),[]).append((rot,float(v)))
    out={k:{} for k in POLICIES}
    def chars(x):return "".join(v for v in x.lower() if v.isalnum())
    for s in a:
        old=a[s][1];new=b[s][1];n=len(old)
        def weight(direction,x,y,single=False):
            row=values[(direction,s,x,y)]
            assert [k for k,t0 in row]==list(range(n))
            return row[0][1] if single else sum(t0 for _,t0 in row)/n
        lex=[[difflib.SequenceMatcher(None,chars(x),chars(y),autojunk=False).ratio() for y in new] for x in old]
        once=[[weight(0,x,y,True) for y in new] for x in old]
        free=[[weight(0,x,y) for y in new] for x in old]
        rev=[[weight(1,y,x) for y in new] for x in old]
        matrices=dict(Lex=lex,Single=once,Forward=free,Sym=((np.array(free)+np.array(rev))*.5).tolist())
        mats[s]=matrices
        for key in out:
            idx=range(n) if key=="Sorted" else permute(matrices[key])
            choices=out[key][s]={x:new[j] for x,j in zip(old,idx,strict=True)}
            assert set(choices.values())==set(new)
    return out,mats
def quality(pred):
    oracle={s.capitalize():dict(r.fields(s,1)) for s in r.ALT}
    assert set(oracle)==set(pred)
    miss={}
    for s in oracle:
        assert set(pred[s])==set(oracle[s]) and set(pred[s].values())==set(oracle[s].values())
        miss[s]=[k for k in sorted(oracle[s]) if pred[s][k]!=oracle[s][k]]
    return dict(wrong=sum(map(len,miss.values())),miss=miss)

def context(m,s,a):
    agent.old.register(m)
    assert s=="100401" and a=="Judge" and m in l.MODELS
    menus=public()
    queries,labels=tasks(menus)
    files=[Path(__file__),DOC,*br.files(m),Path(agent.__file__),Path(agent.old.__file__),Path(j.__file__)]
    return menus,queries,labels,dict(model=m,seed=s,arm=a,menus=hx(menus),queries=hx(queries),labels=hx(labels),
                                   files={**r.inputs(),**c.pins(files)})
def assets(f):return c.pins([f/"environment.json",f/"options.json"])
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    menus,queries,labels,sig=context(m,s,a)
    assert not c.dest(1004,m,s,a).exists()
    f=c.folder(1004,m,s,a,job);f.mkdir(exist_ok=False)
    eng=br.init(m,s,f,None)
    ids,letters=encode(eng.tok,queries)
    print(m,len(ids),letters,flush=True)
    scores=j.predict(eng,ids,letters)
    put(f/"options.json",scores)
    assert sig==context(m,s,a)[-1]
    put(f/"sealed.json",dict(job=job,sig=sig,ids=hx([ids,letters]),hashes=assets(f),
        seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    menus,queries,labels,sig=context(m,s,a)
    f=c.folder(1004,m,s,a,job);seal=read(f/"sealed.json")
    assert seal["sig"]==sig and seal["job"]==job and seal["hashes"]==assets(f)
    ids,letters=encode(c.get_tokenizer(m),queries)
    assert hx([ids,letters])==seal["ids"]
    pred,mats=solve(menus,labels,read(f/"options.json"))
    diagnostic={k:quality(t) for k,t in pred.items()}
    cost={}
    for key in POLICIES:
        take=[len(tok) for tok,(i,service,name,rot,_) in zip(ids,labels,strict=True)
             if key=="Sym" or i==0 and (key=="Forward" or (key=="Single" and rot==0))]
        cost[key]=dict(passes=len(take),tokens=sum(take))
    assert [cost[k]["passes"] for k in POLICIES]==[0,0,30,210,420]
    result=dict(model=m,seed=s,arm=a,pred=pred,diagnostic=diagnostic,matrices=mats,cost=cost,letters=letters,
        seconds=seal["seconds"],peak=seal["peak"])
    print(m,{k:v["wrong"] for k,v in diagnostic.items()},cost,flush=True)
    c.certify(f,c.dest(1004,m,s,a),result,job)
def pre(*models):
    rng=np.random.default_rng(1004)
    for n in range(1,8):
        x=rng.standard_normal((n,n))
        best=permute(x)
        assert best==max(itertools.permutations(range(n)),key=lambda y:sum(x[i,j0] for i,j0 in enumerate(y)))
    for m in models:
        menus,queries,labels,sig=context(m,"100401","Judge")
        ids,letters=encode(c.get_tokenizer(m),queries)
        # Verifier fixture only. Neither score generation nor solving uses this table.
        test=np.zeros((420,10))
        for j0,(i,service,name,rot,order) in enumerate(labels):
            inv=r.fields(service.lower(),1)
            if i:inv={v:k for k,v in inv.items()}
            test[j0,order.index(inv[name])]=1
        pred,mats=solve(menus,labels,test)
        for k in ("Single","Forward","Sym"):assert quality(pred[k])["wrong"]==0
        print(m,"passed",len(ids),max(map(len,ids)),letters,flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
