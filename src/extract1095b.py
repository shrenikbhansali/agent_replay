"""Rebuild teacher approvals, service calls and canonical text for both previously collected grids."""
import os,sys,sqlite3
from pathlib import Path
import prior1067 as maps
from prior1067 import q,c,l,d,ROOT,sha,read,hx
import selection1001 as lang
import cxstats as st
HERE=Path(__file__).resolve()
DOC=ROOT/"notes/1095_pre.md"
def task(m,study):
    if study==1095:
        s="106601"
        data,ref,src,path,pins=maps.history(m,s)
        tk=q.r.CachedSize(c.get_tokenizer(m))
        gens,bits=maps.practice(tk,m,s,data,ref,src,path)
        labels=bits["exact"];cap=maps.CAP
        keys=[x["key"] for x in data["practice"]];n=len(keys)
        seq=d.sequence(data,"practice")
        prompts=[d.prompt(*r) for r in seq]
        assert hx(prompts)==read(src/"sealed.json")["design"]["practice"]["prompts"]
        expected=[d.form(d.intended(x,w,cur)) for x,w,cur,p in seq]
        pins.update(c.pins([maps.HERE,maps.DOC]))
        def convert(y):
            v=maps.maps.valid(tk,y)
            return d.form(v) if v else None
    else:
        assert study==1096
        s="94301"
        b,weight,book,src,sig=lang.context(m,s,"T")
        tk=q.r.CachedSize(c.get_tokenizer(m))
        items,evidence=lang.verified_set(tk,b,book,src,m,s,"Four")
        prompts,choices=lang.f.design(b,book,s)
        assert read(src/"sealed.json")["details"]["prompt"]==hx(prompts)
        gens=read(src/"generations.json");labels=evidence["grades"];cap=lang.CAP
        keys=[x["key"] for x in b["wave1"]];n=len(keys)
        expected=[lang.v.shift(x,t)["call"] for x in b["wave1"] for t in (b["books"]["0"],book) for j in range(2)]
        assert len(items)==sum(bool(sum(v)) for v in labels)
        pins=sig["files"]
        def convert(y):
            op,v=lang.parse(l.answer(tk,y,cap=cap))
            return op+" "+lang.dump(v) if op and v is not None else None
    assert n==len(set(keys))==len(labels)
    assert len(gens)==len(prompts)==len(expected)==4*n
    # Some different dialogue ids can contain the exact same string. Record those coincidences.
    approved=[];literal=[];normalized=[]
    for i,y in enumerate(gens):
        accepted=labels[i//4][i%4]
        record=convert(y)
        if study==1095 and accepted and record!=expected[i]:
            # Numeric JSON has two spellings of integral coordinates. Check equality as in the original grader.
            v=maps.maps.valid(tk,y)
            x,world,current,earlier=seq[i]
            refvalue=d.intended(x,world,current)
            assert v==refvalue and d.valid(v) and d.valid(refvalue)
            assert d.unpack(v)==d.unpack(refvalue)
            assert d.form({**v,"BBOX":refvalue["BBOX"]})==expected[i]
            assert all(left==right for left,right in zip(v["BBOX"],refvalue["BBOX"],strict=True))
            normalized.append([i,hx(record),hx(expected[i])])
            print("numeric",i,v["BBOX"],refvalue["BBOX"],flush=True)
            record=d.form(refvalue)
        assert (record==expected[i])==bool(accepted)
        approved.append(hx(record) if accepted else "")
        if accepted:
            raw=l.answer(tk,y,cap=cap)
            assert raw["stopped"] and not raw["special"]
            literal.append(hx(raw["text"]))
        else:literal.append("")
    assert all(expected[i]==expected[i+1]!=expected[i+2]==expected[i+3] for i in range(0,4*n,4))
    assert all(len(set(prompts[i:i+4]))==4 for i in range(0,4*n,4))
    design=dict(keys=keys,prompts=hx(prompts),targets=list(map(hx,expected)),
        indices=list(map(hx,prompts)),total=len(prompts),distinct=len(set(prompts)))
    return dict(seed=s,model=m,domain=study,job=os.environ["SLURM_JOB_ID"],design=design,labels=labels,
           responses=approved,literal=literal,normalized=normalized,pins={**pins,**c.pins([HERE,DOC,Path(st.__file__),Path(l.__file__)])})
def main(m,ids="1095,1096"):
    for j in ids.split(","):
        v=task(m,int(j))
        print(j,m,v["design"]["total"],v["design"]["distinct"],sum(map(sum,v["labels"])),flush=True)
        st.export(st.RESULTS/j/"verified"/(m+".json"),v)
if __name__=="__main__":main(*sys.argv[1:])

