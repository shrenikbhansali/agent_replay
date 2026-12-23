"""Orthogonal name and value interventions in the same verified edit."""
import os,sys,time,sqlite3,itertools,json
from pathlib import Path
from collections import Counter
import numpy as np
import persist1006 as prior
from persist1006 import d0,cheap,base,full,p,d,r,t,c,br,ap,l,hx,sha,read,put,q,CAP,ROOT
DOC=ROOT/"notes/1008_pre.md";EXT=ROOT/"notes/1009_pre.md"
# N,V in order 00,10,01,11
CELLS=((0,0),(1,0),(0,1),(1,1))
GRID=list(itertools.product("HA","HA",range(2),range(2),range(2)))
RULES=dict(Joint=(.5,0.,0.,.5),Separate=(0.,.5,.5,0.),Independent=(.25,)*4,
           Coherent=(1.,0.,0.,0.),Names=(0.,1.,0.,0.),Values=(0.,0.,1.,0.),Both=(0.,0.,0.,1.))
METRICS=("exact","both","explicit","hidden","kept_wrong","method","valid","keys","all_edits","all_retained",
         "repaired","map_both","map_explicit","map_hidden","map_kept_wrong","has_hidden","has_explicit","foreign")

def context(m,s,a):
    assert a in RULES
    docs,origin,parent,bundle,book,sig=full.context(m,s,"Auto_Cross_Free")
    docs2,panels,tasks=d0.checked()
    assert docs==docs2
    files=[Path(__file__),DOC,EXT,Path(full.__file__),Path(prior.__file__),prior.DOC,Path(d0.__file__),d0.DOC,d0.MANIFEST]
    return docs,origin,parent,book,panels,tasks,dict(sig,arm=a,files={**sig["files"],**c.pins(files)})
def earlier(prev,role,v,reverse):
    body={k:prev[k] for k in sorted(prev,reverse=bool(reverse))}
    assert role not in body
    return {**body,role:v} if reverse else {role:v,**body}
def render(mnu,x,old):
    return "\n\n".join([r.HEAD,mnu,"Previous state:\n"+old,
            "Dialogue:\nSystem: "+x["after"][0]+"\nUser: "+x["after"][1]])
def prior_text(x,prev,language,book):
    s=x["service"]
    names=d.fields(s,"H") if language=="H" else book[s]
    obj={names[k]:v for k,v in prev.items()}
    assert len(obj)==len(prev)
    text=d.method(s,language)+" "+json.dumps(obj,ensure_ascii=False,separators=(",",":"))
    assert r.parse_text(text)==(d.method(s,language),obj)
    return text
def weigh(rule):
    z=RULES[rule]
    weights=[z[CELLS.index((int(m!=h),v))]/8 for m,h,v,i,j in GRID]
    assert sum(weights)==1
    return weights
def encode(items,book,a):
    visible=[({k:x[k] for k in ("service","key","before","after","dialogue")},u) for x,u in items]
    pairs,census=d0.pairs(visible)
    assert pairs
    schedule=[];targets=[];order=[];sign=[];weights=weigh(a)
    menu=full.menus(book)
    for offset in range(0,len(pairs),2):
        step=[]
        for pair in pairs[offset:offset+2]:
            for index,row in enumerate(pair):
                x=row["x"];k=x["key"];s=x["service"]
                order.append(k)
                old={}
                for h,v,i in itertools.product("HA",range(2),range(2)):
                    prev=earlier(x["before"],row["role"],pair[index^v]["v"],i)
                    old[h,v,i]=prior_text(x,prev,h,book)
                assert len(set(old.values()))==8
                current={(m,j):full.form(s,row["values"],m,j,book) for m,j in itertools.product("HA",range(2))}
                assert r.parse_text(current["H",0])==(d.method(s,"H"),row["values"])
                targets.append(current["H",0])
                sign.append([old[h,v,i] for h,v,i in sorted(old)])
                for (m,h,v,i,j),w in zip(GRID,weights,strict=True):
                    user=render(menu[m],x,old[h,v,i])
                    step.append((k+f"_{m}{h}{v}{i}{j}",user,current[m,j],w))
        schedule.append(step)
    assert census["paired"]==len(set(order))==len(order)
    return schedule,dict(order=hx(order),targets=hx(targets),prior_hx=hx(sign),dictionary=hx(book),
                         census=census,credit=weights)
def validate(rows):
    # Per request, the prior, target and menu each have fixed marginals across the first three rules.
    common=None
    for rule in ("Joint","Separate","Independent"):
        marginal=[Counter() for _ in range(5)]
        for (m,h,v,i,j),w in zip(GRID,weigh(rule),strict=True):
            for col,index in enumerate(((h,v,i),(m,j),m,int(m!=h),v)):marginal[col][index]+=w
        if common is None:common=marginal
        assert common==marginal
    assert all(x*y==0 for x,y in zip(weigh("Joint"),weigh("Separate"),strict=True))
    assert all(z==(x+y)/2 for x,y,z in zip(weigh("Joint"),weigh("Separate"),weigh("Independent"),strict=True))
    for step in rows:
        assert len(step) in (64,128)
        for offset in range(0,len(step),64):
            pair=step[offset:offset+64]
            bins=[[Counter() for i in (1,2)] for _ in CELLS]
            for i0 in (0,32):
                table=dict(zip(GRID,pair[i0:i0+32],strict=True))
                for m,h,v,i,j in GRID:
                    name,enc,lab,w=table[m,h,v,i,j]
                    assert name.endswith(f"_{m}{h}{v}{i}{j}")
                    assert lab==table[m,"H",0,0,j][2] and enc==table[m,h,v,i,0][1]
                    idx=CELLS.index((int(m!=h),v))
                    bins[idx][0].update(enc);bins[idx][1].update(lab)
                # In joint and separate each tokenized prior occurs under two opposite menus.
                # Compare exchange across menus at fixed prior language, value and order.
                for v,i in itertools.product(range(2),repeat=2):
                    assert Counter(table["H","H",v,i,0][1]+table["A","A",v,i,0][1])==Counter(
                        table["A","H",v,i,0][1]+table["H","A",v,i,0][1])
            assert all(q0==bins[0] for q0 in bins),("pair histogram",[(len(v[0]),sum(v[0].values())) for v in bins])
def trainset(tk,accepted,book,a):
    steps,info=encode(accepted,book,a)
    rows=l.tokenize(tk,steps);validate(rows)
    cost=l.summarize(rows);n=info["census"]["paired"]
    assert cost["n"]==32*n and cost["mass"]==n and cost["steps"]==(n+3)//4
    assert cost["nonzero"]==8*n*sum(z>0 for z in RULES[a])
    return rows,dict(**info,common=hx([[(rid,x,y) for rid,x,y,w in step] for step in rows]),step_hash=hx(rows))

def layout(panels,tasks,k):
    assert k in (0,1)
    ps=[];book={};normal=[];design=[]
    def add(text):
        key=hx(text)
        if key not in book:book[key]=len(ps);ps.append(text)
        j=book[key];assert text==ps[j]
        return j
    for tag in d0.PANELS:
        for x in panels[tag]:
            out=[]
            for n in range(2):
                text=render(r.menu(k),x,r.form(x["service"],dict(sorted(x["before"].items())),k^n))
                assert text==r.prompt(x,k,"X" if n else "C",0,0,True)
                out.append(add(text))
            normal.append((x,out,tag))
        for row in tasks[tag]:
            x=row["x"];s=x["service"];slots=[]
            for n,v in CELLS:
                value=row["wrong" if v else "v"];choices=[]
                for world,last in itertools.product(range(2),range(2)):
                    y=prior.answer(row,world)
                    prev=prior.insert(y["before"],row["role"],value,last)
                    text=render(r.menu(k),x,r.form(s,prev,k^n))
                    if k==n==0:assert text==prior.prompt(x,prev)
                    choices.append(add(text))
                slots.append(choices)
            assert len(set(itertools.chain(*slots)))==16
            design.append((row,slots,tag))
    assert len(normal)==700 and len(design)==420
    return ps,normal,design
def evaluation(tk,panels,tasks,k):
    ps,normal,design=layout(panels,tasks,k)
    ids=l.inputs(tk,ps)
    assert max(map(len,ids))+CAP<=4096
    return ids,normal,design,dict(inputs=hx(ids),prompts=hx(ps),layout=hx([normal,design]),queries=len(ids),k=k)

def metric(row,world,prop,k):
    x=prior.answer(row,world);s=x["service"];name,args=prop
    grade=r.grade(x,k,0,prop,True)
    fields=r.fields(s,k);method=grade["method"]
    def parts(v,ok):
        explicit=bool(ok and v.get(row["role"]) in x["answers"][row["role"]])
        hidden=bool(ok and v.get(row["keep"]) in x["answers"][row["keep"]])
        stale=bool(ok and v.get(row["role"])==row["wrong"])
        return [explicit and hidden,explicit,hidden,stale]
    data={q0:args.get(f) for q0,f in fields.items()} if method else None
    common=parts(data,method)
    fixed=r.translate(s,k,name,args);mapped=parts(fixed,fixed is not None)
    assert grade["exact"]<=common[0] and grade["reconciled"]<=mapped[0]
    if k==0:assert list(map(int,[grade["exact"],*common]))==prior.metric(row,world,prop)[:5]
    def exists(f):return bool(args is not None and any(v in x["answers"][f] for v in args.values()))
    return list(map(int,[grade["exact"],*common,method,grade["valid"],grade["keys"],grade["edit"],grade["carry"],
            grade["reconciled"],*mapped,exists(row["keep"]),exists(row["role"]),grade["foreign"]]))
def analyze(normal,design,proposed,k):
    routine=[]
    for x,ids,tag in normal:
        rows=[]
        for pos in ids:
            g=r.grade(x,k,0,proposed[pos],True)
            rows.append([g[y] for y in ("exact","reconciled","edit","carry","valid")])
        routine.append(rows)
    result=[[[metric(row,t0//2,proposed[pos],k) for t0,pos in enumerate(group)] for group in slots]
                 for row,slots,tag in design]
    y=np.array(result);assert y.shape==(420,4,4,len(METRICS))
    return dict(matrix=result,routine=routine,keys=[row["x"]["key"] for row,_,_ in design],
          normal_keys=[x["key"] for x,_,_ in normal],metrics=METRICS,cells=CELLS,k=k)

def prep(tk,docs,origin,book,panels,tasks,s,a):
    items,stat=base.verify_items(tk,docs,origin,s)
    rows,details=trainset(tk,items,book,a)
    ev,normal,design,info=evaluation(tk,panels,tasks,1)
    return rows,ev,normal,design,dict(**details,collect=stat,**info)
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    docs,origin,parent,book,panels,tasks,sig=context(m,s,a)
    assert not c.dest(1008,m,s,a).exists()
    f=c.folder(1008,m,s,a,job);f.mkdir(exist_ok=False)
    eng=br.init(m,s,f,parent)
    rows,ids,normal,design,details=prep(q.r.CachedSize(eng.tok),docs,origin,book,panels,tasks,s,a)
    print(m,a,l.summarize(rows),len(ids),flush=True)
    bill=l.train(eng,rows)
    ap.core.save(eng,f/"adapter.safetensors")
    t1=time.monotonic();print("trained",round(t1-t0,2),flush=True)
    put(f/"generations.json",l.generate(eng,ids,cap=CAP))
    assert context(m,s,a)[-1]==sig
    put(f/"sealed.json",dict(job=job,sig=sig,details=details,bill=bill,hashes=base.assets(f,True),
        seconds=time.monotonic()-t0,prep_train_s=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    docs,origin,parent,book,panels,tasks,sig=context(m,s,a)
    f=c.folder(1008,m,s,a,job);z=read(f/"sealed.json")
    assert z["job"]==job and z["sig"]==sig and z["hashes"]==base.assets(f,True)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,normal,design,details=prep(tk,docs,origin,book,panels,tasks,s,a)
    assert details==z["details"]
    l.checkbill(z["bill"],rows)
    gens=read(f/"generations.json");assert len(gens)==len(ids)
    result=analyze(normal,design,[r.parse(l.answer(tk,x,cap=CAP)) for x in gens],1)
    result.update(model=m,seed=s,arm=a,details=details,cost=l.summarize(rows),seconds=z["seconds"],
           prep_train_s=z["prep_train_s"],padded=z["bill"]["padded"],inputs=sum(map(len,ids)),outputs=sum(map(len,gens)),
           peak=z["peak"])
    print(m,a,np.array(result["matrix"])[:,:,:,0].min(2).mean(0),flush=True)
    c.certify(f,c.dest(1008,m,s,a),result,job)
def get(m,s,a):
    *_,sig=context(m,s,a)
    cert=c.dest(1008,m,s,a)/"checked.json";z=read(cert)
    f=c.folder(1008,m,s,a,z["gpu"]);sealed=read(f/"sealed.json")
    assert z["sealed"]==sha(f/"sealed.json") and z["summary"]==sha(cert.with_name("summary.json"))
    assert sealed["sig"]==sig and sealed["hashes"]==base.assets(f,True)
    return f/"adapter.safetensors",[cert,f/"sealed.json"]

def pre(m,s="99101"):
    docs,origin,parent,book,panels,tasks,sig=context(m,s,"Joint")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ids,normal,design,details=prep(tk,docs,origin,book,panels,tasks,s,"Joint")
    print(m,"Joint",l.summarize(rows),flush=True)
    for a in RULES:
        w=weigh(a)
        alt=[[(key,x,y,w[i%32]) for i,(key,x,y,v) in enumerate(step)] for step in rows]
        assert l.summarize(alt)["mass"]==details["census"]["paired"]
    for k in (0,1):
        ids,normal,design,j0=evaluation(tk,panels,tasks,k)
        test=analyze(normal,design,[("",None)]*len(ids),k)
        assert not np.array(test["matrix"]).any()
        for row,slots,tag in design:
            for w in (0,1):
                x=prior.answer(row,w)
                for v in (0,1):
                    g=r.parse_text(r.form(x["service"],d.teacher(x),v))
                    obs=metric(row,w,g,k)
                    assert obs[0]==int(k==v) and obs[10]==1
                    assert not metric(row,1-w,g,k)[10]
    print(m,"passed",details["census"]["paired"],len(ids),flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
