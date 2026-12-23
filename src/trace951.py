"""Reconstruct 945 and 951 from their sealed token IDs, then repair mixed outputs.
Extra baselines include an invalid-schema fallback and preserved successes.
"""
from pathlib import Path
import os,sys
import numpy as np
import binding951 as z
from binding951 import rev,alg,c,br,parse,dump,l,read,sha,hx,CAP
import cxstats as st
ROOT=st.ROOT
OUT=st.RESULTS/"951"/"traces"

def callfile(study,m,s,a,pins):
    d=c.dest(study,m,str(s),a)
    summ=st.check(study,m,s,a,pins)
    cert=read(d/"checked.json")
    folder=c.folder(study,m,str(s),a,cert["gpu"])
    path=folder/"generations.json";sealed=folder/"sealed.json"
    assert cert["sealed"]==sha(sealed)
    assert read(sealed)["hashes"][str(path.relative_to(ROOT))]==sha(path)
    pins.update(c.pins([path,sealed]))
    return summ,read(path)

def valid(x,menu):
    op,fields=x
    if op not in menu or fields is None:return False
    spec=menu[op]["fields"]
    return {k for k in spec if spec[k]==2}<=set(fields)<=set(spec) and all(isinstance(v,str) for v in fields.values())

def evaluate(x,target,menu):
    op,fields=x
    correct=op==target["action"]
    keys=correct and fields is not None and set(fields)==set(target["args"])
    exact=keys and dump(fields)==dump(target["args"])
    legal=valid(x,menu)
    assert not exact or legal
    return dict(exact=int(exact),method=int(correct),keys=int(keys),legal=int(legal))

def extract(tk,b,m,s,a,pins):
    alignment,probes=callfile(951,m,s,a,pins)
    current,current_gen=callfile(945,m,s,a,pins)
    legacy,old_gen=callfile(943 if a=="B" else 944,m,s,a,pins)
    if a=="B":legacy=legacy["dev_eval"];old_gen=old_gen["dev_eval"]
    public=z.public(b);archive=z.lookup(b)
    learned,ambiguity,obs=z.infer(tk,public,archive,probes)
    assert learned==alignment["alignment"] and obs==alignment["obs"] and ambiguity==alignment["ambiguity"]
    menu={v:alg.parse(x) for v,x in public.items()}
    modes=(*alg.MODES,"Oracle")
    allmaps={v:{**learned[v],"Oracle":b["books"][v]} for v in z.VERSIONS}
    index={v:{k:rev.crosswalk(d) for k,d in allmaps[v].items()} for v in z.VERSIONS}
    assert len(old_gen)==len(current_gen)==2920 and current["views"]==rev.VIEWS
    _,info=rev.design(b)
    assert info==current["info"]
    columns={}
    def record(name,grades):
        for key,val in grades.items():columns.setdefault(name+"/"+key,[]).append(int(val))
    def load(y):return parse(l.answer(tk,y,cap=CAP))
    for i,x in enumerate(b["dev_eval"]):
        v=info[i]["version"]
        target=rev.shift(x,b["books"][v])
        for j,view in enumerate(z.VIEWS):
            raw=load(old_gen[4*i+j])
            for k,book in allmaps[v].items():
                fixed=z.transform(*raw,book)
                g=evaluate(fixed,target,menu[v])
                assert g["exact"]==alignment["results"][k]["grades"]["exact"][i][j]
                if k=="Oracle":assert g["exact"]==legacy["grades"]["strict"][i][j]
                record("legacy"+view+"_"+k,g)
        outcomes={}
        for j,view in enumerate(rev.VIEWS):
            proposal=load(current_gen[4*i+j])
            old=evaluate(proposal,x,menu["0"])
            g=evaluate(proposal,target,menu[v])
            assert g["exact"]==current["grades"]["exact"][i][j]
            assert old["exact"]==current["grades"]["old_exact"][i][j]
            assert g["legal"]==current["grades"]["well_formed_schema"][i][j]
            outcomes[view]=g
            record(view,g)
            for k,book in allmaps[v].items():
                repaired=rev.convert(*proposal,book,index[v][k])
                y=evaluate(repaired,target,menu[v])
                if k=="Oracle":assert y["exact"]==current["grades"]["aligned_exact"][i][j]
                # Each legitimate current call must survive byte-equivalent.
                if g["legal"]:assert repaired==proposal
                record(view+"_"+k,y)
            record(view,{k:mat[i][j] for k,mat in current["grades"].items() if k not in g})
        # Simulated re-decode with current menu only, dropping examples when schema fails.
        for name in ("E","W","C"):
            choice=name if outcomes[name]["legal"] else "F"
            record(name+"_retryF",outcomes[choice])
    assert all(len(v)==730 for v in columns.values())
    cost={k:{v:d[v] for v in ("inputs","outputs")} for k,d in
           [("legacy4",legacy),("current4",current),("offline80",alignment)]}
    return dict(cost=cost,columns=columns,matched=[r["match"] for r in info],versions=[r["version"] for r in info],
         retrieval=hx(info),quality=alignment["quality"],ambiguity=ambiguity)

def main(m,s,*arms):
    s=str(s)
    b=z.p.benchmark(s)
    tk=br.replay.CachedSize(c.get_tokenizer(m))
    for a in arms:
        pins=c.pins([Path(__file__),Path(z.__file__),Path(alg.__file__),Path(rev.__file__),Path(st.__file__),
                     z.DOC,rev.DOC,z.p.data.OUT/"checked.json"])
        q=extract(tk,b,m,s,a,pins)
        print(m,s,a,{k:round(np.mean(v)*100,2) for k,v in q["columns"].items()
            if k.endswith("/exact") and k.split("/")[0] in ("E","C","W","F","E_retryF","E_Both","legacyL_Both")})
        st.export(OUT/m/s/(a+".json"),dict(job=os.environ["SLURM_JOB_ID"],model=m,seed=s,arm=a,pins=pins,**q))
if __name__=="__main__":main(*sys.argv[1:])
