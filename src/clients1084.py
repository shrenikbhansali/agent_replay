"""One logged action per response, degree-preserving reassignment between older and current clients."""
from collections import Counter,defaultdict
import sqlite3,sys,os,itertools,json,time,tempfile
from pathlib import Path
import graph1084 as g
import repeat1080 as base
from repeat1080 import stem,old,w,c,q,l,d,put,sha,read,hx,ROOT,ap,br,CAP
from graph1084 import DOC,e,ROWS,EDGES,ARMS
HERE=Path(__file__).resolve()
OP="Swatch"
def context(m,s,a):
    g.fit(a);assert a in ARMS and s in ("107301","107302","107303")
    fixture,f,z,trail,sig=base.context(m,s,"Replay")
    return fixture,f,z,trail,dict(seed=s,model=m,arm=a,files={**sig["files"],**c.pins([DOC,HERE,g.HERE,base.HERE])})
def approved(tk,fixture,f,z,trail,s):
    log,seq,ids,design=old.collect(tk,fixture,f,z,trail)
    prior=defaultdict(list)
    for j,(op,text,k,y) in enumerate(log):
        if op!=OP:continue
        params=json.loads(text.split("\nEarlier call: ")[1].split("\n\nUser: ")[0].split(" ",1)[1])
        assert e.valid(OP,params)
        prior[k].append(params)
    assert len(prior)==256 and all(len(x)==2 for x in prior.values())
    items=[];header=stem.headers(tk)
    for j,(op,text,k,y) in enumerate(log):
        if op!=OP or not y:continue
        answer=w.valid(tk,OP,y)
        user=text.split("\n\nUser: ")[1].split("\n\nCurrent tool documentation: ")[0]
        assert g.extract(user)==answer["side"]
        calls=sorted(prior[k],key=lambda x:g.label(x,answer))
        assert [g.label(x,answer) for x in calls]==[0,1]
        assert calls[0]["side"]==calls[1]["side"]
        suffix=y[len(header[OP]):]
        assert header[OP]+suffix==y and suffix[-1]==tk.eos_token_id
        items.append((hx([k,text]),user,calls,answer,suffix))
    assert len(items)>64 and len(set(x[0] for x in items))==len(items)
    items.sort(key=lambda x:hx(["1084order",s,x[0]]))
    return items,header
def physical(tk,s,items,heads):
    titles=g.names(s)
    texts=[g.prompt(titles,i,j,origin[k],user) for key,user,origin,answer,y in items for i,j,k in ROWS]
    assert len(texts)==len(set(texts))==32*len(items)
    ids=l.inputs(tk,texts)
    assert len({tuple(x) for x in ids})==len(ids)
    ranks={k:j for j,k in enumerate(sorted([t[0] for t in items],key=lambda k:hx(["1084rank",s,k])))}
    grid=[];table=[];pos=0
    for key,user,origin,answer,y in items:
        x=[t+heads[OP] for t in ids[pos:pos+32]];pos+=32
        assert max(map(len,x))+len(y)<=4096
        grid.append((key,x,y,origin,answer,ranks[key]))
        table.append((key,hx(x),y))
    meta=dict(n=len(items),names=titles,prompts=hx(texts),physical=hx(table),ranks=hx(ranks),
         approved=hx(items),answers=hx([(k,y) for k,x,y in table]))
    return grid,meta
def allocate(grid,meta,a):
    mode,install=g.fit(a)
    masses=[];steps=[];marginals=[];signs={};where=Counter()
    for first in range(0,len(grid),4):
        batch=[];hist=Counter()
        for key,cube,y,calls,answer,rank in grid[first:first+4]:
            weights=g.schedule(mode,install,rank,len(grid));masses.append(weights)
            for amount,(i,j,k),x in zip(weights,ROWS,cube,strict=True):
                if amount:
                    observed=g.label(calls[k],answer)
                    assert signs.setdefault((i,j),observed)==observed==g.flip(install,i,j)
                    where[i,j]+=1
                    for v in x:hist[v]+=amount
                batch.append((key,x,y,amount/16))
        steps.append(batch);marginals.append(hx(sorted(hist.items())))
    cost=l.summarize(steps)
    assert cost["n"]==32*cost["mass"]==32*len(grid)
    assert cost["nonzero"]==(16 if mode=="Full" else 8)*len(grid)
    assert len(signs)==(8 if mode in ("Separate","Link") else 16)
    solutions=g.solutions(signs)
    assert len(solutions)==(4 if mode=="Separate" else 2)
    selected=solutions[0]
    known=[[selected[i]^selected[4+j] for j in g.N] for i in g.N]
    return steps,dict(**meta,active=hx(marginals),schedule=hx(masses),solutions=solutions,decoder=known,
                    support=[[i,j,signs[i,j],where[i,j]] for i,j in sorted(signs)],installed=install)
def service(grid,fixture):
    # Verify all possible positive edges at both profile settings using actual image bytes.
    queries={}
    for key,cube,y,calls,answer,rank in grid:
        for args in (*calls,answer):
            for b in (0,1):queries[e.key(OP,b,args)]=(OP,b,args)
    live=w.invoke(fixture,queries.values())
    for key,cube,y,calls,answer,rank in grid:
        for p,current,k in itertools.product((0,1),repeat=3):
            past=live[e.key(OP,p,calls[k])];next_call=live[e.key(OP,current,answer)]
            back=g.convert(calls[0],calls[0]["side"],0)
            assert back==calls[0]
            restored=live[e.key(OP,current,back)]
            assert next_call["display"]!=past["display"] and next_call["object"]==restored["object"]
            assert (p^current==k)==(past["sha"]==restored["sha"])==(past["object"]==next_call["object"])
    return dict(calls=len(live),hash=hx(live))
def evaluation(tk,s,fixture,heads):
    xs=[x for x in fixture["groups"]["test"] if x["op"]==OP]
    assert len(xs)==100
    seq={};raws=[];records=[]
    titles=g.names(s)
    for world in (0,1):
        items=[];ps=[]
        for x in xs:
            assert x["objects"][0]==x["objects"][1][::-1]
            for v in (0,1):
                for i,j in EDGES:
                    p=g.bit(world,i);current=g.bit(world,j)
                    t=(x,v^p,0,current,p,0)
                    prior=d.unpack(x,v^p,p)
                    assert prior["channels"]==x["objects"][v]
                    request=x["users"][0];value=g.extract(request)
                    assert d.unpack(x,v^p,current,0)==g.convert(prior,value,g.flip(world,i,j))
                    ps.append(g.prompt(titles,i,j,prior,request));items.append(t)
                    if world==0:records.append((i,j,prior,value))
        seq[str(world)]=items
        if world==0:raws=ps
        else:assert ps==raws
    ids=l.inputs(tk,raws)
    assert len(set(raws))==len({tuple(x) for x in ids})==len(ids)==3200
    assert max(map(len,ids))+CAP<=4096
    design=dict(**w.describe(raws,ids),heads=heads,inputs_with_stem=hx([x+heads[OP] for x in ids]),records=hx(records))
    return seq,records,ids,heads,design
def prep(tk,m,s,a,fixture,f,z,trail):
    g.theorem()
    items,heads=approved(tk,fixture,f,z,trail,s)
    grid,meta=physical(tk,s,items,heads)
    steps,info=allocate(grid,meta,a)
    seq=evaluation(tk,s,fixture,heads)
    return steps,seq,dict(**info,evaluation=seq[-1]),grid
def grade(tk,pack,fixture,info,raw,trial=False):
    seq,records,ids,heads,design=pack
    assert raw["0"]==raw["1"] and set(seq)==set(raw)=={"0","1"}
    if trial:
        direct=[g.convert(prior,val,0) for i,j,prior,val in records]
        cost=[0]*len(records)
    else:
        assert all(len(y)<=CAP and y[:len(heads[OP])]==heads[OP] for y in raw["0"])
        proposal,budget=w.outputs(tk,{"0":seq["0"]},{"0":ids},{"0":raw["0"]})
        direct=proposal["0"];cost=budget["0"]
    symbolic=[];edit=[]
    for (i,j,prior,val),choice in zip(records,direct,strict=True):
        orientation=info["decoder"][i][j]
        symbolic.append(g.convert(prior,val,orientation))
        edit.append(g.convert(prior,choice["side"],orientation) if choice is not None else None)
    predictions=dict(Direct=direct,Symbolic=symbolic,AgentEdit=edit)
    live=w.invoke(fixture,[w.action(t,a) for group in seq.values() for actions in predictions.values()
                   for t,a in zip(group,actions,strict=True)])
    panels={}
    for k,items in seq.items():
        panel=panels[k]={key:w.score(items,v,cost if key!="Symbolic" else [0]*len(items),fixture,live)
                             for key,v in predictions.items()}
        panel["Direct"]["outputs"]=hx(raw[k])
        if int(k)==info["installed"] and len(info["solutions"])==2:
            assert all(panel["Symbolic"]["grades"]["success"])
            assert panel["AgentEdit"]["grades"]["success"]==panel["Direct"]["grades"]["edit"]
    for r,(i,j,prior,val) in enumerate(records):
        for key in predictions:
            left,right=(panels[n][key]["grades"]["success"][r] for n in ("0","1"))
            if (i,j) in g.D:assert left==right
            else:assert left+right<=1
    return panels,live
def assets(f):return old.assets(f)
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    fixture,f,z,trail,sig=context(m,s,a)
    assert not c.dest(1084,m,s,a).exists()
    folder=c.folder(1084,m,s,a,job);folder.mkdir(exist_ok=False)
    eng=br.init(m,s,folder,None)
    rows,pack,meta,grid=prep(q.r.CachedSize(eng.tok),m,s,a,fixture,f,z,trail)
    print(m,s,a,l.summarize(rows),meta["support"],flush=True)
    bill=l.train(eng,rows)
    ap.core.save(eng,folder/"adapter.safetensors");t1=time.monotonic()
    sequences,records,ids,heads,design=pack
    output=stem.generate(eng,sequences["0"],ids,heads)
    # One decoding. Duplicate the IDs in the file for verification by the two scoring calls.
    put(folder/"generations.json",{"0":output,"1":output})
    assert context(m,s,a)[-1]==sig
    put(folder/"sealed.json",dict(job=job,sig=sig,steps=hx(rows),details=meta,bill=bill,hashes=assets(folder),
        seconds=time.monotonic()-t0,train=t1-t0,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    fixture,f,z,trail,sig=context(m,s,a)
    folder=c.folder(1084,m,s,a,job);proof=read(folder/"sealed.json")
    assert proof["sig"]==sig and proof["job"]==job and proof["hashes"]==assets(folder)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,pack,meta,grid=prep(tk,m,s,a,fixture,f,z,trail)
    assert proof["steps"]==hx(rows) and proof["details"]==meta
    l.checkbill(proof["bill"],rows)
    audit=service(grid,fixture)
    panels,records=grade(tk,pack,fixture,meta,read(folder/"generations.json"))
    body=dict(details=meta,panels=panels,train=proof["train"],seconds=proof["seconds"],peak=proof["peak"],
        cost=l.summarize(rows),padded=proof["bill"]["padded"],rendered=audit)
    w.register(folder,1084,job,m,s,a,body,records)
def pre(m,s="107301"):
    fixture,f,z,trail,sig=context(m,s,"Separate")
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,pack,meta,grid=prep(tk,m,s,"Separate",fixture,f,z,trail)
    assert service(grid,fixture)["calls"]>0
    same={};seen=set()
    for a in ARMS:
        steps,info=allocate(grid,{k:meta[k] for k in ("n","names","prompts","physical","ranks","approved","answers")},a)
        for k in ("n","names","physical","active","answers","ranks","approved"):
            assert info[k]==meta[k]
        assert info["schedule"] not in seen
        seen.add(info["schedule"])
        cost=l.summarize(steps)
        for k,v in cost.items():
            if k!="nonzero":assert same.setdefault(k,v)==v
        if a in ("Separate","Link0","Link1","Cover0","Full1"):
            panels,records=grade(tk,pack,fixture,info,{"0":[],"1":[]},trial=True)
            with tempfile.TemporaryDirectory(dir=ROOT/"runs") as tmp:w.receipt(Path(tmp),dict(panels=panels),records)
        print(m,s,a,len(info["solutions"]),cost,flush=True)
    print("passed",m,s,len(seen),meta["active"],flush=True)
if __name__=="__main__":{"pre":pre,"run":run,"verify":verify}[sys.argv[1]](*sys.argv[2:])
