"""Shared, token-auditable decoding for exploratory studies beginning at 937."""
import sqlite3
import hashlib, json, os, time
from pathlib import Path
import numpy as np
import apigen921 as ap
from grade712 import parse, dump

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/"results/program"
read=ap.load_json
hx=ap.hx

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):
            h.update(b)
    return h.hexdigest()

def put(p,x,pretty=False):
    with Path(p).open("x") as f:
        json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False,
                  indent=2 if pretty else None,separators=None if pretty else (",",":"))
        f.write("\n")

def pins(files):
    return {str(Path(p).resolve().relative_to(ROOT)):sha(p) for p in files}

def basefiles(m):
    return [Path(__file__), ROOT/"env"/(m+".json"),
            *[ROOT/"src"/(n+".py") for n in ("apigen921","schoollm","lmcore","grade712",
                     "prompt710","generate526","weights879")]]

def folder(study,model,seed,tag,job):
    assert all(str(s).replace("_","").isalnum() for s in (study,model,seed,tag,job))
    return ROOT/"runs"/f"cx{study}_{model}_{seed}_{tag}_{job}"

def dest(study,model,seed,tag):
    return P/str(study)/model/str(seed)/tag

def get_tokenizer(m):
    from transformers import AutoTokenizer
    tk=AutoTokenizer.from_pretrained(str(ROOT/"models"/m),local_files_only=True,trust_remote_code=False)
    if tk.pad_token_id is None:tk.pad_token=tk.eos_token
    return tk

def load921(m,seed,arm):
    q=P/"921_apigen"/m/str(seed)/arm/"checked.json"
    proof=read(q)
    j=proof["gpu"]
    d=ap.run_folder(m,seed,arm,j)
    z=read(d/"sealed.json")
    assert z["job"]==j and z["model"]==m and int(seed)==z["seed"] and z["arm"]==arm
    assert proof["sealed"]==sha(d/"sealed.json") and proof["summary"]==sha(q.with_name("summary.json"))
    assert z["parent_sha"]==sha(d/"parent.safetensors") and z["out_sha"]==sha(d/"outputs.json")
    return d,q

def encode(tk,text):
    return tk.encode(text,add_special_tokens=False)

def chat(tk,text):
    return ap.gen.chat(tk,text)

def decoded(tk,ids):
    return tk.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)

def prep(tk,rows):
    # Each row contains a user message and, optionally, an assistant prefix.
    inputs=[chat(tk,p)+prefix for p,prefix in rows]
    return tk(inputs,add_special_tokens=False).input_ids

def greedy(r,seqs,bs=64,cap=96,budget=44000):
    """Input IDs already contain any forced prefix. Generated IDs include eos."""
    import torch
    tok=r.tok
    pad,eos=tok.pad_token_id,tok.eos_token_id
    order=sorted(range(len(seqs)),key=lambda k:len(seqs[k]))
    result=[None]*len(order)
    r.net.eval()
    i=0
    with torch.inference_mode():
        while i<len(order):
            end=min(len(order),i+bs)
            while end>i+1 and len(seqs[order[end-1]])*(end-i)>budget:end-=1
            inds=order[i:end]
            i=end
            n=len(inds); w=len(seqs[inds[-1]])
            assert w+cap<=4096 and w>0
            x=np.full((n,w),pad,dtype=np.int64);a=np.zeros_like(x)
            for b,j in enumerate(inds):
                x[b,-len(seqs[j]):]=seqs[j]
                a[b,-len(seqs[j]):]=1
            out=r.net.generate(input_ids=torch.as_tensor(x,device="cuda"),attention_mask=torch.as_tensor(a,device="cuda"),
                       use_cache=True,max_new_tokens=cap,do_sample=False,num_beams=1,pad_token_id=pad,eos_token_id=eos)
            for j,y in zip(inds,out[:,w:].cpu().tolist(),strict=True):
                if eos in y:y=y[:y.index(eos)+1]
                result[j]=y
    return result

def unpack(tk,pref,ids,cap=96):
    assert ids and len(ids)<=cap and (ids[-1]==tk.eos_token_id or len(ids)==cap)
    assert tk.eos_token_id not in ids[:-1] and min(ids)>=0 and max(ids)<len(tk)
    stopped=ids[-1]==tk.eos_token_id
    raw=ids[:-1] if stopped else ids
    s=decoded(tk,raw)
    clean=tk.decode(raw,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    return dict(text=pref+clean,stopped=stopped,special=(s!=clean))

def assessed(p,x):
    """Score permissive 921 first-line match alongside a complete stopped JSON call."""
    op,args=parse(p)
    strict=int(op==x["action"] and args is not None and dump(args)==dump(x["args"]))
    z=ap.grade_text(p['text'],x)
    assert strict<=z['joint']
    oth=dict(text=p["text"].strip(),stopped=True,special=False)
    nm,u=parse(oth)
    if not nm or u is None:
        oth["text"]=next((s.strip() for s in oth["text"].splitlines() if s.strip()),"")
        nm,u=parse(oth)
    ok=bool(u is not None and nm==x['action'])
    keyok=ok and set(u)==set(x["args"])
    vals=ok and sorted(dump(a) for a in u.values())==sorted(dump(a) for a in x["args"].values())
    assert z["joint"]==int(ok and dump(u)==dump(x["args"]))
    return dict(**z,strict=strict,keyset=int(keyok),bag=int(vals),stopped=int(p["stopped"])),nm,u

def certify(d,o,summary,job,extra=None):
    o.mkdir(parents=True,exist_ok=False)
    put(o/"summary.json",summary,True)
    put(o/"checked.json",dict(cpu=os.environ["SLURM_JOB_ID"],gpu=job,
            sealed=sha(d/"sealed.json"),summary=sha(o/"summary.json"),**(extra or {})),True)
    print("CERTIFIED",o,flush=True)

