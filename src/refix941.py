"""Re-grade 941 continuations with their actual prefix token IDs, including SentencePiece.
Retains original seal and grades for comparison. No decoding on a model.
"""
import sqlite3
import sys,os
from pathlib import Path
import numpy as np
import switch941 as s
from switch941 import c,br,l,read,put,sha,hx,dump
def decode(tk,prefix,context,ids,cap=96):
    response=l.answer(tk,ids,cap=cap)
    if not prefix:return response
    raw=ids[:-1] if response["stopped"] else ids
    def dec(seq,skip=False):
        return tk.decode(seq,skip_special_tokens=skip,clean_up_tokenization_spaces=False)
    # Use the actual assistant prefix to recover the whitespace of tokenizers
    # which strip a word boundary when decoding a fresh sequence.
    old=dec(context)
    assert old.endswith(prefix)
    full=dec(context+raw)
    assert full.startswith(old)
    new=full[len(old)-len(prefix):]
    response["text"]=new
    return response

def one(m,seed,arm,tk):
    pre=c.dest(941,m,seed,arm)
    q=read(pre/"checked.json");original=read(pre/"summary.json")
    job=q["gpu"]
    d=c.folder(941,m,seed,arm,job)
    assert q["sealed"]==sha(d/"sealed.json") and q["summary"]==sha(pre/"summary.json")
    z=read(d/"sealed.json")
    assert z["job"]==job and z["hashes"]==c.pins([d/"generations.json",d/"environment.json"])
    w,rows,spec,stale,sig=s.context(m,seed,arm)
    assert sig==z["sig"]
    seqs=s.tokenize(tk,rows,spec)
    assert hx(seqs)==z["ids"]
    gen=read(d/"generations.json")
    data=[];compared=0;equal=0;checks=0
    width=len(s.VIEWS)
    for i,((p,pref),truth,inp,out) in enumerate(zip(rows,spec,seqs,gen,strict=True)):
        response=decode(tk,pref,inp,out)
        if pref:
            whole=c.encode(tk,l.chat(tk,p)+pref+" "+dump(truth[-1]))
            assert whole[:len(inp)]==inp
            test=decode(tk,pref,inp,whole[len(inp):]+[tk.eos_token_id],cap=160)
            assert s.assess(test,truth)[0]
            checks+=1
            j=i//width*width+s.VIEWS.index(s.VIEWS[i%width][0])
            assert spec[j]==truth
            free=l.answer(tk,gen[j])
            if s.assess(free,truth)[1]:
                compared+=1
                equal+=int(free["text"].strip()==response["text"].strip())
        data.append(s.assess(response,truth))
    values=np.array(data,dtype=int).reshape(len(stale),width,-1)
    g={k:values[:,:,i] for i,k in enumerate(s.FIELDS)}
    old=np.array(original["grades"]["exact"])
    for k,v in g.items():
        assert np.all(np.array(original["grades"][k])[:,:6]==v[:,:6])
    assert checks==324
    changes=(g["exact"]!=old).sum(0).tolist()
    original.update(grades={k:v.tolist() for k,v in g.items()},
            levels={k:{v:round(100*val,4) for v,val in zip(s.VIEWS,x.mean(0))} for k,x in g.items()},
            forced=dict(comparable=compared,agree=equal,gold_checks=checks,changed=changes))
    print(m,seed,arm,compared,equal,changes,flush=True)
    dest=c.dest("941b",m,seed,arm)
    if (dest/"checked.json").exists():
        cert=read(dest/"checked.json")
        assert cert["summary"]==sha(dest/"summary.json") and cert["sealed"]==q["sealed"]
        assert original==read(dest/"summary.json")
        return
    c.certify(d,dest,original,job,extra=dict(fix=c.pins([Path(__file__),pre/"checked.json"])))

if __name__=="__main__":
    models,seeds,arms=[k.split(",") for k in sys.argv[1:]]
    for m in models:
        tk=br.replay.CachedSize(c.get_tokenizer(m))
        for seed in seeds:
            for arm in arms:one(m,seed,arm,tk)

