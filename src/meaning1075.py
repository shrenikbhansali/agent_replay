"""Reusable rule selection from documentation alone. Score both option orders and joint solutions."""
import os,itertools,sys,sqlite3,time,collections
from pathlib import Path
import numpy as np
import stock1072 as stock
from stock1072 import letters,judge,c,br,l
from stock1072 import d,once,old,ROOT,read,sha,hx,put
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1075_pre.md"
ARMS=("Isolated","Rotated","Joint","Neutral","NeutralAll")
OPS=d.OPERATIONS
DEFS={
    "Window":("The record numbered stop belongs to the interval being exported.",
              "The record numbered stop is the first one beyond the interval being exported."),
    "Swatch":("A color is entered as its red, green and blue intensities in that order.",
              "A color is entered as its blue, green and red intensities in that order."),
    "Daily":("The leftmost number is the month number, the next one is the day number.",
             "The leftmost number is the day number, the next one is the month number."),
    "UTC":("The offset is the number of hours to add to UTC to get local time. A positive value means east.",
           "The offset is the number of hours to subtract from UTC to get local time. A positive value means west.")
}
def setup():
    prompts=[];annotations=[]
    for op,v,role,meaning in itertools.product(OPS,(0,1),(0,1),(0,1)):
        text=d.WORDS[op][v][role][meaning]
        names=sorted(range(2),key=lambda j:hx(["1075",op,text,DEFS[op][j]]))
        for rotate in (0,1):
            keys=names[::1-2*rotate]
            question=("Read one description of a tool.\n"+d.DESIGN[op][0]+" "+d.DESIGN[op][1]+"\n\n"
                      "Documentation: "+text+"\n\nWhich option below describes exactly what this documentation means?\n")
            question+="\n".join(ch+". "+DEFS[op][q] for ch,q in zip("AB",keys))
            question+="\nRespond with ONLY the letter of the best option."
            prompts.append([dict(role="system",content="You compare API documentation. Follow the requested format exactly."),
                            dict(role="user",content=question)])
            annotations.append([op,v,role,meaning,keys,rotate])
    assert len(set(map(hx,prompts)))==len(prompts)==64
    direct,labels=once.questions()
    for sysmsg,user in direct:
        a=user["content"]
        oldq="Which change is necessary to get exactly the same result as the earlier invocation with the current tool? Choose one rule that works for all ordinary inputs to this tool."
        newq="The conventions might be identical or they might differ. Which option would yield exactly the original result with the current tool for all ordinary inputs?"
        assert a.count(oldq)==1
        user["content"]=a.replace(oldq,newq).replace(once.KEEP,"Use the same argument values in the current call. No conversion is needed.")
        prompts.append([sysmsg,user])
    assert len(set(map(hx,prompts)))==len(prompts)==136
    return prompts,annotations,labels
def context(m,s,a):
    assert s=="107501" and a=="Read" and m in stock.MODELS
    old.register(m)
    prompts,labels,direct=setup()
    # No access to the stock generations, invocations, fixture, or responses.
    pins=c.pins([HERE,DOC,stock.HERE,d.HERE,once.HERE,Path(letters.__file__),Path(judge.__file__),
           Path(old.__file__),ROOT/"src/wide956.py",*br.files(m)])
    return prompts,labels,direct,dict(model=m,seed=s,arm=a,pins=pins,prompts=hx(prompts),setup=hx([labels,direct]))
def select(queries,order,rot):
    assert len(order)==2
    a={j:float(queries[i]) for i,j in enumerate(order)}
    return a[0]-a[1]
def solve(labels,direct,ids,abc,logits):
    assert len(labels)==64 and len(direct)==72 and np.shape(logits)==(136,len(abc)) and np.isfinite(logits).all()
    values=collections.defaultdict(list);costs=collections.defaultdict(list)
    for j,(op,v,role,code,order,rot) in enumerate(labels):
        key=(op,v,role,code)
        assert len(values[key])==rot and sorted(order)==[0,1]
        values[key].append(select(logits[j],order,rot))
        costs[key].append(len(ids[j]))
    original=once.solve(direct,ids[64:],abc,logits[64:])
    result={a:{} for a in ARMS}
    for op,v in itertools.product(OPS,(0,1)):
        matching={}
        for role in (0,1):
            r0=values[op,v,role,0];r1=values[op,v,role,1]
            decision=int(sum(r0)<sum(r1))
            matching[role,0]=decision;matching[role,1]=1-decision
        base=[(op,v,r,t) for r,t in itertools.product((0,1),repeat=2)]
        for a in ARMS:
            if a in ("Neutral","NeutralAll"):
                q=[original[hx(once.description(op,cur,prev,v))] for cur,prev in d.PROFILES]
                picked=[t["once" if a=="Neutral" else "cycled"] for t in q]
                n=[n for t in q for n in (t["tokens"][:1] if a=="Neutral" else t["tokens"])]
                inferred=[];gaps=[]
            else:
                inferred=[];n=[];gaps=[]
                for key in base:
                    vals=values[key][:1] if a=="Isolated" else values[key]
                    inferred.append(int(sum(vals)<0) if a!="Joint" else matching[key[-2:]])
                    gaps.append(sum(vals)/len(vals));n.extend(costs[key][:len(vals)])
                picked=[once.choice(op,inferred[cur+2],inferred[prev]) for cur,prev in d.PROFILES]
            refs=[once.choice(op,cur,prev) for cur,prev in d.PROFILES]
            result[a].setdefault(("test","word")[v],{})[op]=dict(choices=picked,answers=refs,
                correct=sum(x==y for x,y in zip(picked,refs)),passes=len(n),tokens=sum(n),inputs=n,
                inferred=inferred,gaps=gaps,absolute=sum(x==y for x,y in zip(inferred,[0,1,0,1])) if inferred else None)
    return result
def assets(f):
    return c.pins([f/"environment.json",f/"scores.json"])
def run(m,s,a):
    import torch
    t0=time.monotonic();job=os.environ["SLURM_JOB_ID"]
    prompts,labels,direct,sig=context(m,s,a)
    assert not c.dest(1075,m,s,a).exists()
    f=c.folder(1075,m,s,a,job);f.mkdir(exist_ok=False)
    eng=br.init(m,s,f,None)
    ids,abc=letters.encode(eng.tok,prompts)
    start=time.monotonic()
    pred=judge.predict(eng,ids,abc)
    spent=time.monotonic()-start
    put(f/"scores.json",pred)
    assert sig==context(m,s,a)[-1]
    put(f/"sealed.json",dict(job=job,sig=sig,inputs=hx([ids,abc]),hashes=assets(f),seconds=time.monotonic()-t0,
            compute=spent,peak=torch.cuda.max_memory_allocated()),True)
def verify(job,m,s,a):
    prompts,labels,direct,sig=context(m,s,a)
    f=c.folder(1075,m,s,a,job);z=read(f/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==assets(f)
    ids,abc=letters.encode(c.get_tokenizer(m),prompts)
    assert hx([ids,abc])==z["inputs"]
    results=solve(labels,direct,ids,abc,read(f/"scores.json"))
    body=dict(model=m,seed=s,arm=a,result=results,seconds=z["seconds"],compute=z["compute"],peak=z["peak"])
    print(m,{a:[sum(v["correct"] for v in row.values()) for row in res.values()] for a,res in results.items()},flush=True)
    c.certify(f,c.dest(1075,m,s,a),body,job)
def pre(*models):
    for m in models:
        prompts,labels,direct,sig=context(m,"107501","Read")
        ids,abc=letters.encode(c.get_tokenizer(m),prompts)
        scores=np.zeros((len(ids),len(abc)))
        for j,(op,v,role,code,order,rot) in enumerate(labels):scores[j,order.index(code)]=5
        correct={hx(once.description(op,c1,r,v)):once.choice(op,c1,r)
                 for op,(c1,r),v in itertools.product(OPS,d.PROFILES,(0,1))}
        for j,row in enumerate(direct,64):scores[j,row["columns"].index(correct[row["key"]])]=5
        results=solve(labels,direct,ids,abc,scores)
        for a,res in results.items():
            for n,table in res.items():
                assert len(table)==4 and all(row["correct"]==4 for row in table.values())
                assert sum(t["passes"] for t in table.values())==dict(Isolated=16,Rotated=32,Joint=32,Neutral=16,NeutralAll=36)[a]
        print("passed",m,len(ids),max(map(len,ids)),flush=True)
if __name__=="__main__":{"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])
