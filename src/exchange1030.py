"""Exchanging literal examples between successful calls on single-attempt streams."""
import os,sys,time,sqlite3,itertools
from collections import Counter
from pathlib import Path
import numpy as np
import swappable1029 as registry
import selection1001 as u
from selection1001 import f,r,p,q,v,c,l,ap,br,ROOT,sha,read,put,hx,CAP,dump,parse
DOC=ROOT/"notes/1030_pre.md"
RULES=("Replay","Block","Slot","Any","Reverse","Half","Drop","Warn","SwapOrder")
TEST="XCFE"
def split(a):
    deployment,policy=a.split("_")
    assert deployment in registry.SOURCES and policy in RULES
    return deployment,policy
def context(m,s,a):
    split(a)
    b,w,book,d,sig=u.context(m,s,"T")
    files=[Path(__file__),DOC,registry.DOC,Path(registry.__file__)]
    return b,w,book,d,dict(sig,arm=a,files={**sig["files"],**c.pins(files)})

def render(row,examples,warn=False):
    header=p.HEAD+(v.WARN if warn else "")
    return "\n\n".join([header,row["menu"]]+(["Examples:\n"+"\n\n".join(examples)] if examples else [])+[row["request"]])
def logs(tk,b,book,d,m,s):
    ids,choices,details=f.encode(tk,b,book,s)
    assert details==read(d/"sealed.json")["details"]
    responses=read(d/"generations.json")
    assert len(ids)==len(responses)==733*4
    saved=read(c.dest(1000,m,s,"Grid")/"summary.json")["tables"]
    def allow(src):
        positions=registry.layout(b,s,src)
        inputs=[ids[x["idx"]] for x in positions]
        outputs=[responses[x["idx"]] for x in positions]
        assert len({row["idx"] for row in positions})==len(outputs)==len(inputs)==733
        accepted,text,labels=admit(tk,b,book,positions,inputs,outputs)
        assert labels==[saved["Four"]["grades"][i][z["idx"]%4] for i,z in enumerate(positions)]
        if src=="One":assert sum(labels)==saved["One"]["accepted"]
        census=registry.census(positions,labels,s)
        return accepted,text,dict(**census,view=src,inputs=sum(map(len,inputs)),outputs=sum(map(len,outputs)),
              inputs_hash=hx(inputs),outputs_hash=hx(outputs))
    return allow

def admit(tk,b,book,positions,inputs,outputs):
    # The other three generations are not in scope. The historical registry is used to grade the
    # observed call. Each demo below is reconstructed only as displayed on an admitted prompt.
    menus=[b["menus"][4],p.declarations(b,4,book)]
    rows=[];text=[];labels=[]
    for x,z,pi,y in zip(b["wave1"],positions,inputs,outputs,strict=True):
        assert x["key"]==z["key"]
        name,args=parse(l.answer(tk,y,cap=CAP))
        expected=v.shift(x,book if z["menu"] else b["books"]["0"])
        ok=name==expected["action"] and args is not None and dump(args)==dump(expected["args"])
        labels.append(int(ok))
        if not ok:continue
        assert y[-1]==tk.eos_token_id
        docs=p.retrieval(b,x,4)
        assert tuple(doc["key"] for doc in docs)==z["docs"]
        examples=tuple(v.exemplar(doc,book if z["lang"] else None) for doc in docs)
        rows.append(z)
        text.append(dict(menu=menus[z["menu"]],request="Dialogue:\n"+p.history(x),
                         examples=examples,observed=pi,emitted=y))
    assert l.inputs(tk,[render(row,row["examples"]) for row in text])==[row["observed"] for row in text]
    return rows,text,labels
def batches(rows,s):
    # Every compatible Block pair occupies two consecutive positions of a four-record step.
    trade,_=registry.pairs(rows,s,"Block")
    pairs=[];singles=[]
    for i,row in enumerate(rows):
        if (i,0) in trade:
            j,k=trade[i,0]
            assert k==0 and trade[i,1]==(j,1)
            if i<j:pairs.append([i,j])
        else:singles.append(i)
    def salted(i):return hx(["1030order",s,rows[i]["key"]])
    singles.sort(key=salted)
    units=[sorted(pair,key=salted) for pair in pairs]+[singles[j:j+2] for j in range(0,len(singles),2)]
    units.sort(key=lambda a:(len(a)==1,hx(["1030batch",s,[rows[i]["key"] for i in a]])))
    order=[i for a in units for i in a]
    assert sorted(order)==list(range(len(rows)))
    reverse={i:j for j,i in enumerate(order)}
    assert all(reverse[i]//4==reverse[j]//4 for (i,k),(j,h) in trade.items())
    return order,pairs

def replace(rows,s,rule,blocks):
    table={}
    if rule in ("Block","Slot","Any","Half","Reverse"):
        mode=rule if rule in ("Slot","Any") else "Block"
        table,_=registry.pairs(rows,s,mode,rule!="Reverse")
        if rule=="Half":
            groups=sorted(blocks,key=lambda a:hx(["1030half",s,[rows[i]["key"] for i in a]]))
            active={i for a in groups[:len(groups)//2] for i in a}
            table={k:v for k,v in table.items() if k[0] in active}
    if rule=="SwapOrder":table={(i,j):(i,1-j) for i in range(len(rows)) for j in range(2)}
    assert all(k==table[v] for k,v in table.items())
    if rule!="SwapOrder":
        assert all(rows[i]["docs"][j]==rows[a]["docs"][t] and rows[i]["lang"]!=rows[a]["lang"]
                   for (i,j),(a,t) in table.items())
    return table
def trainset(tk,evidence,s,rule):
    rows,text,info=evidence
    assert len(rows)==len(text)==info["total"]
    order,blocks=batches(rows,s);table=replace(rows,s,rule,blocks)
    original=Counter();delivered=Counter();moves=[];prompts=[];disagree=0
    for i,(obs,row) in enumerate(zip(rows,text,strict=True)):
        original.update(row["examples"])
        result=[]
        for j in (0,1):
            k,h=table.get((i,j),(i,j))
            if rule=="Drop":continue
            result.append(text[k]["examples"][h])
            disagree+=int(rows[k]["lang"]!=obs["menu"])
        delivered.update(result)
        prompts.append(render(row,result,rule=="Warn"))
        if result!=list(row["examples"]):moves.append(i)
    if rule!="Drop":assert original==delivered
    tokens=l.inputs(tk,prompts)
    assert max(len(x)+len(row["emitted"]) for x,row in zip(tokens,text))<=4096
    if rule=="Replay":assert tokens==[t["observed"] for t in text]
    if rule in ("Block","Slot","Any","Half","Reverse"):
        assert len(moves)==len(set(i for i,_ in table))
        assert all((tokens[i]!=row["observed"])==(i in moves) for i,row in enumerate(text))
    def hist(inds,base):
        return Counter(v0 for i in inds for v0 in (text[i]["observed"] if base else tokens[i]))
    if rule in ("Block","Slot","Any","Half","Reverse"):
        assert hist(order,True)==hist(order,False)
    steps=[];baseinputs=[]
    for i in range(0,len(order),4):
        batch=order[i:i+4]
        if rule in ("Replay","Block","Half"):
            assert hist(batch,True)==hist(batch,False)
            assert Counter(text[k]["examples"] for k in batch)==Counter(
               tuple(text[table.get((k,j),(k,j))[0]]["examples"][j] for j in range(2)) for k in batch)
        steps.append([(rows[k]["key"],tokens[k],text[k]["emitted"],1.) for k in batch])
        baseinputs.append([text[k]["observed"] for k in batch])
    targets=hx([[(k,y) for k,x,y,w in step] for step in steps])
    assert l.summarize(steps)["n"]==len(text)
    return steps,dict(collect=info,targets=targets,original=hx(baseinputs),step_hash=hx(steps),
              order=hx(order),trade=hx(sorted(table.items())),moved=len(moves),slots=len(table),
              mismatched=disagree,offered=0 if rule=="Drop" else 2*len(rows),
              examples=hx(sorted(original.items())),emitted_tokens=sum(len(t["emitted"]) for t in text))

def panel(tk,b):
    raw,info,_=r.render(b)
    ev={}
    for k in TEST+"D":
        views,group=("DL","legacy") if k=="D" else (r.VIEWS,"current")
        texts=raw[group][views.index(k)::len(views)]
        ev[k]=l.inputs(tk,texts)
        assert len(ev[k])==730 and max(map(len,ev[k]))+CAP<=4096
    return ev,info
def prep(tk,b,book,d,m,s,a):
    src,rule=split(a)
    evidence=logs(tk,b,book,d,m,s)(src)
    rows,q0=trainset(tk,evidence,s,rule)
    ev,info=panel(tk,b)
    return rows,ev,info,dict(**q0,eval_hash={k:hx(ids) for k,ids in ev.items()},version=hx(info))
def grade(tk,ev,b,info):
    assert set(ev)==set(TEST+"D")
    result={"D":l.grade(tk,ev["D"],b["dev_eval"],views="D",cap=CAP)["strict"][:,0].tolist()}
    idx={k:v.crosswalk(b["books"][k]) for k in ("2","3")}
    for view in TEST:
        rows=[]
        for x,y,props in zip(b["dev_eval"],ev[view],info,strict=True):
            ver=props["version"];book=b["books"][ver]
            z=l.answer(tk,y,cap=CAP)
            g=dict(zip(v.FIELDS,v.assess(z,x,book,idx[ver]),strict=True))
            name,args=r.f.translate(b,x,ver,parse(z));gold=v.shift(x,book)
            fix=name==gold["action"] and args is not None and dump(args)==dump(gold["args"])
            assert not g["exact"] or fix
            rows.append([int(g["exact"]),int(g["well_formed_schema"]),int(fix),int(g["method"]),int(g["old_method"]),int(g["keys"]),int(g["value_bag"])])
        for name,col in zip(("","valid","aligned","method","old_method","keys","values"),zip(*rows),strict=True):
            result[name+view]=list(col)
    return result
def run(m,s,a):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    b,w,book,source,sig=context(m,s,a)
    assert not c.dest(1030,m,s,a).exists()
    folder=c.folder(1030,m,s,a,job);folder.mkdir(exist_ok=False)
    engine=br.init(m,s,folder,w)
    rows,ev,info,details=prep(q.r.CachedSize(engine.tok),b,book,source,m,s,a)
    print(m,a,l.summarize(rows),details["moved"],flush=True)
    bill=l.train(engine,rows)
    ap.core.save(engine,folder/"adapter.safetensors")
    t1=time.monotonic();print("trained",a,round(t1-t0,2),flush=True)
    gens={}
    for k,seqs in ev.items():
        gens[k]=l.generate(engine,seqs,cap=CAP)
        print(k,len(seqs),round(time.monotonic()-t0,2),flush=True)
    put(folder/"generations.json",gens)
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,details=details,bill=bill,hashes=r.assets(folder,True),
             seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,s,a):
    b,w,book,source,sig=context(m,s,a)
    folder=c.folder(1030,m,s,a,job)
    z=read(folder/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==r.assets(folder,True)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ev,info,details=prep(tk,b,book,source,m,s,a)
    assert details==z["details"]
    l.checkbill(z["bill"],rows)
    y=read(folder/"generations.json")
    assert set(y)==set(ev)
    g=grade(tk,y,b,info)
    result=dict(model=m,seed=s,arm=a,details=details,cost=l.summarize(rows),seconds=z["seconds"],
             prep_train_s=z["prep_train_s"],padded=z["bill"]["padded"],peak=z["peak"],grades=g,
             inputs=sum(sum(map(len,w0)) for w0 in ev.values()),outputs=sum(sum(map(len,w0)) for w0 in y.values()))
    print(a,{k:round(np.mean(v)*100,2) for k,v in g.items()},flush=True)
    c.certify(folder,c.dest(1030,m,s,a),result,job)

def pre(m,s="94301"):
    b,w,book,d,sig=context(m,s,"One_Replay")
    tk=q.r.CachedSize(c.get_tokenizer(m));fn=logs(tk,b,book,d,m,s)
    for src in registry.SOURCES:
        data=fn(src);target=None
        for rule in (RULES if src=="One" else ("Replay","Block","Slot")):
            rows,details=trainset(tk,data,s,rule)
            check=[details[k] for k in ("order","targets","original","examples")]
            if target is None:target=check
            assert target==check
            print(m,src,rule,l.summarize(rows),details["moved"],flush=True)
    ev,info=panel(tk,b)
    assert set(ev)==set(TEST+"D")
    if c.dest(1001,m,s,"T").joinpath("checked.json").exists():
        import again1010 as w10
        folder,_=w10.previous(1001,m,s,"T",u.context(m,s,"T")[-1])
        out=read(folder/"generations.json")
        chosen0={k:out["current"][r.VIEWS.index(k)::len(r.VIEWS)] for k in TEST}
        chosen0["D"]=out["legacy"][::2]
        g=grade(tk,chosen0,b,info)
        ref=read(c.dest(1001,m,s,"T")/"summary.json")
        for k in TEST:
            d0=ref["current"]["grades"]
            for a,t0 in [("","exact"),("aligned","reconciled"),("valid","well_formed_schema"),("method","method"),
                         ("values","value_bag"),("keys","keys"),("old_method","old_method")]:
                assert g[a+k]==np.array(d0[t0])[:,r.VIEWS.index(k)].tolist()
        assert g["D"]==np.array(ref["legacy"]["grades"]["strict"])[:,0].tolist()
    print(m,"passed",flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
