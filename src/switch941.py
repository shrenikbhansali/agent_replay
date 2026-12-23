"""Does a verified replay update change sensitivity to a new call contract?"""
import sqlite3
import os,sys,time
from pathlib import Path
import numpy as np
import bridge940 as br
from bridge940 import c,l,ap,ROOT,read,put,sha,hx
from grade712 import parse,dump
DOC=ROOT/"notes/941_pre.md"
VIEWS=("O","M","W","V","E","J","Otool","Mtool")
FIELDS=("exact","method","keys","valid","values","legacy","map","automatic","auto_wrong","auto_changed",
        "obsolete_exact","stopped")
HEAD='Respond with ONLY one tool call in the exact format: tool_name {"param": value}\nNo explanations or extra text.'
INSTR="\nUse today's argument names exactly as listed, even if earlier versions differ."
ALIASES=dict(a="first_operand",b="second_operand",base="base_length",bpm="tempo",date="date_string",
    digits="include_digits",freq1="start_frequency",freq2="end_frequency",height="altitude",
    hour="hours",input_format="source_format",intervals="time_slots",k="rank",length="size",
    lowercase="include_lowercase",matrix_a="left_matrix",matrix_b="right_matrix",minute="minutes",
    nested_list="input_list",num_at_bats="at_bats",num_hits="hits",numbers="values",nums="array",
    output_format="target_format",point1="first_point",point2="second_point",point_a="first_point",
    point_b="second_point",precision="decimal_places",s="input_string",scores="marks",
    special_chars="include_symbols",str1="first_string",str2="second_string",text="phrase",
    uppercase="include_uppercase",vector_a="first_vector",vector_b="second_vector",weights="coefficients")

def groups(b):
    names=sorted(b["tools"],key=lambda n:hx(["release941",n]))
    assert len(names)==32
    return {n:i//8 for i,n in enumerate(names)}

def changes(b,idx):
    grp=groups(b)
    maps={}
    for name in sorted(b["tools"]):
        params=sorted(b["pages"][name]["parameters"])
        if idx=="V":
            maps[name]={k:"v2_"+k for k in params}
        elif idx==grp[name]:
            k=min((k for k in params if k not in ("precision","bpm")),key=lambda k:hx(["941",name,k]))
            assert ALIASES[k] not in params
            maps[name]={k:ALIASES[k]}
        else:maps[name]={}
    return maps

def moved(args,delta):
    return {delta.get(k,k):a for k,a in args.items()}

def render_menu(b,maps):
    parts=[]
    for n in sorted(b["tools"]):
        sd=b["pages"][n]["parameters"]
        ps=", ".join(maps[n].get(k,k)+":"+sd[k].get("type","any") for k in sorted(sd))
        parts.append(n+"("+ps+")")
    return "Available tools:\n"+"\n".join(parts)

def build():
    b=ap.build_apigen_stream()
    ev=[x for x in b["dev_eval"] if x["novel_strict"]]
    grp=groups(b)
    updates={v:changes(b,v) for v in (*range(4),"V","W")}
    menus={i:render_menu(b,dm) for i,dm in updates.items()}
    rows=[];spec=[];stale=[]
    for x in ev:
        n=x["action"]
        examples=ap.render_prompt(x["q"],3,"R",b,exclude_key=x["key"]).split("\n\nExamples:\n",1)[1].rsplit("\n\nRequest: ",1)[0]
        stale.append(int("\nCall: "+n+" " in examples))
        for view in VIEWS:
            v=view[0]
            ix=(grp[n]+1)%4 if v=="O" else (v if v in ("V","W") else grp[n])
            dm=updates[ix]
            assert bool(dm[n])==(v not in ("W","O"))
            ps=b["pages"][n]["parameters"]
            if dm[n]:assert set(x["args"])&set(dm[n])
            tgt=moved(x["args"],dm[n])
            fields=sorted(moved(ps,dm[n]))
            assert set(tgt)<=set(fields) and len(tgt)==len(x["args"])
            parts=[HEAD+INSTR,menus[ix]]
            if v=="E":parts.append("Examples:\n"+examples)
            if v=="J":
                parts.append("Changes (previous -> current):\n"+"\n".join(
                         f"{name}: {k} -> {a}" for name in sorted(dm) for k,a in dm[name].items()))
            p="\n\n".join(parts+["Request: "+x["q"]])
            if v=="W":assert p.replace(INSTR,"")==ap.render_prompt(x["q"],3,"F",b)
            pref=n if view.endswith("tool") else ""
            rows.append((p,pref))
            spec.append((n,x["args"],dm[n],fields,tgt))
    assert len(ev)==162 and len(rows)==len(spec)==162*len(VIEWS)
    return rows,spec,stale

def tokenize(tk,rows,spec):
    txt=[l.chat(tk,p)+pref for p,pref in rows]
    ids=tk(txt,add_special_tokens=False).input_ids
    j=[i for i,r in enumerate(rows) if r[1]]
    both=tk([txt[i]+" "+dump(spec[i][-1]) for i in j],add_special_tokens=False).input_ids
    for idx,full in zip(j,both,strict=True):
        assert ids[idx]==full[:len(ids[idx])],(idx,rows[idx][1])
    return ids

def fix_one(a,fields):
    extras=set(a)-set(fields);missing=set(fields)-set(a)
    if len(extras)!=1 or len(missing)!=1:return a
    return moved(a,{next(iter(extras)):next(iter(missing))})

def fix_map(a,dm):
    return moved(a,{k:v for k,v in dm.items() if v not in a})

def assess(response,truth):
    target,old,dm,fields,expected=truth
    op,a=parse(response)
    method=op==target
    ok=method and a is not None
    exact=ok and dump(a)==dump(expected)
    keys=ok and set(a)==set(expected)
    legacy=ok and bool(set(dm)&set(a))
    vals=ok and sorted(map(dump,a.values()))==sorted(map(dump,expected.values()))
    fixed=ok and dump(fix_map(a,dm))==dump(expected)
    auto=ok and dump(fix_one(a,fields))==dump(expected)
    changed=ok and fix_one(a,fields)!=a
    assert not exact or (fixed and auto and keys and vals and not legacy)
    return [exact,method,keys,a is not None,vals,legacy,fixed,auto,changed and not auto,changed,
            ok and bool(dm) and dump(old)==dump(a),response["stopped"]]

def grade(tk,y,rows,spec):
    values=[assess(l.answer(tk,out,prefix=pref),target) for out,(_,pref),target in zip(y,rows,spec,strict=True)]
    mat=np.array(values,dtype=int).reshape(162,len(VIEWS),len(FIELDS))
    return {k:mat[:,:,i] for i,k in enumerate(FIELDS)}

def context(m,seed,arm):
    w,parents=br.bundle(m,seed,arm)
    rows,spec,stale=build()
    sig=dict(files=c.pins([*parents,*br.files(m),Path(__file__),DOC]),design=hx([rows,spec,stale]),
             model=m,seed=str(seed),arm=arm)
    return w,rows,spec,stale,sig

def run(m,seed,arm):
    import torch
    job=os.environ["SLURM_JOB_ID"];t0=time.monotonic()
    w,rows,spec,stale,sig=context(m,seed,arm)
    assert not c.dest(941,m,seed,arm).exists()
    d=c.folder(941,m,seed,arm,job);d.mkdir(exist_ok=False)
    r=br.init(m,seed,d,w)
    seqs=tokenize(r.tok,rows,spec)
    put(d/"generations.json",l.generate(r,seqs))
    assert context(m,seed,arm)[-1]==sig
    put(d/"sealed.json",dict(job=job,sig=sig,ids=hx(seqs),
        hashes=c.pins([d/"generations.json",d/"environment.json"]),
        seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()),True)

def verify(job,m,seed,arm):
    w,rows,spec,stale,sig=context(m,seed,arm)
    d=c.folder(941,m,seed,arm,job);z=read(d/"sealed.json")
    assert z["sig"]==sig and z["job"]==job
    assert z["hashes"]==c.pins([d/"generations.json",d/"environment.json"])
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    seqs=tokenize(tk,rows,spec);assert z["ids"]==hx(seqs)
    gen=read(d/"generations.json")
    g=grade(tk,gen,rows,spec)
    summary=dict(model=m,seed=seed,arm=arm,stale=stale,views=VIEWS,tools=[r[0] for r in spec[::len(VIEWS)]],
            grades={k:x.tolist() for k,x in g.items()},inputs=sum(map(len,seqs)),
            outputs=sum(map(len,gen)),seconds=z["seconds"])
    summary["levels"]={k:{v:round(100*val,4) for v,val in zip(VIEWS,x.mean(0))} for k,x in g.items()}
    print("exact",summary["levels"]["exact"],"automatic",summary["levels"]["automatic"],flush=True)
    c.certify(d,c.dest(941,m,seed,arm),summary,job)

def pre(*models):
    rows,spec,stale=build()
    accepted={k:0 for k in FIELDS}
    for item in spec:
        n,old,dm,fields,expected=item
        for args in (old,expected):
            z=assess(dict(text=n+" "+dump(args),stopped=True,special=False),item)
            assert z[0]==(expected==args) and z[6]
            if args==old and len(dm)==1 and len(args)==len(fields):assert z[7]
    print(len(rows),sum(stale),"retrieved target")
    for m in models:
        tk=br.replay.CachedSize(c.get_tokenizer(m))
        seqs=tokenize(tk,rows,spec)
        print(m,len(seqs),max(map(len,seqs)),flush=True)
if __name__=="__main__":
    {"run":run,"verify":verify,"pre":pre}[sys.argv[1]](*sys.argv[2:])

