"""Which of the matching histories require normalizing the service records at all?"""
import os,sqlite3
from pathlib import Path
import common1092 as paired
from common1092 import t,stem,w,c,d,ROOT,read,hx,sha,SEED,ARM,st
def verify():
    path=st.RESULTS/"1092/primary.json"
    z=read(path)
    f,r,counts,meta,pins=paired.obtain()
    assert z["counts"]==counts and z["records"]==r and z["logs"]==meta
    assert z["pins"]==pins
    pins.update(c.pins([path,Path(__file__)]))
    outputs={}
    for i,m in enumerate(paired.PRIMARY):
        tk=t.q.r.CachedSize(c.get_tokenizer(m))
        heads=stem.headers(tk)
        folder=c.folder(1092,m,SEED,ARM,meta[m]["gpu"])
        ids=read(folder/"generations.json")["grid"]
        for item in r:
            k=item["key"];op=item["op"]
            for cur,cell in enumerate(paired.MATCH[item["choice"][i]]):
                y=ids[item["idx"]+cell]
                assert y[-1]==tk.eos_token_id and y[:len(heads[op])]==heads[op]
                text=c.decoded(tk,y[:-1])
                assert text==t.l.answer(tk,y,cap=t.CAP)["text"]
                assert text.startswith(op+' {"') and hx(text)==item["traces"][cur][i+1]
                val=outputs.setdefault(k+"_"+str(cur),dict(op=op,strict=item["strict"],current=cur,
                    equivalent=item["targets"][cur],different=item["choice"][0]!=item["choice"][1]))
                val[m]=text
    summary={}
    for op in d.OPERATIONS[:2]:
        for sub in ("complete","changed","strict"):
            g=[v for v in outputs.values() if v["op"]==op and (sub=="complete" or v["different" if sub=="changed" else "strict"])]
            u,b=paired.PRIMARY
            key=op+"_"+sub
            s=summary[key]=dict(n=len(g),unique=len(set(v["equivalent"] for v in g)),
                  same=sum(v[u]==v[b] for v in g),canonical=sum(v[u]==v[b]==v["equivalent"] for v in g),
                  same_suffix=sum(v[u][len(op)+3:]==v[b][len(op)+3:] for v in g),
                  match=hx([[hx(v[t0]) for t0 in (u,b,"equivalent")] for v in g]))
            assert s["same"]==s["same_suffix"]
            if op=="Swatch":assert s["same"]==s["n"]==s["canonical"]==s["unique"]
            print(key,s["n"],s["same"],s["canonical"],s["unique"],flush=True)
    st.export(st.RESULTS/"1092/raw.json",dict(job=os.environ["SLURM_JOB_ID"],pins=pins,results=summary))
if __name__=="__main__":verify()
