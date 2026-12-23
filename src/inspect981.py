"""Spot check prompts, anonymize literal values, summarize grammar errors on 981 A."""
import os,sys,re
from collections import Counter
import carry981 as t
from carry981 import c,r,l,read,sha
def main(m,s="94301",aa="Auto_Agreement,Auto_Conflict"):
    bundle=r.checked("A")
    from grade712 import parse
    tk=None
    for suffix in aa.split(","):
        a="A_"+suffix
        b,w,sig=t.context(m,s,a)
        assert bundle==b
        if tk is None:tk=t.br.replay.CachedSize(c.get_tokenizer(m))
        cert=c.dest(981,m,s,a)/"checked.json";z=read(cert)
        folder=c.folder(981,m,s,a,z["gpu"])
        assert z["sealed"]==sha(folder/"sealed.json") and z["summary"]==sha(cert.with_name("summary.json"))
        j=read(folder/"sealed.json")
        assert j["sig"]==sig and j["hashes"]==t.assets(folder)
        raw=[l.answer(tk,y,cap=t.CAP) for y in read(folder/"generations.json")]
        parsed=[parse(q) for q in raw]
        assert t.analyze(bundle,"A",parsed)["matrix"]==read(cert.with_name("summary.json"))["matrix"]
        def clean(u):
            return re.sub(r'(?<![a-zA-Z])"(?:[^"\\]|\\.)*"(?!:)', '"..."', u)
        print(m,a,flush=True)
        for i in [0,1,3,10,11]:
            item=bundle[0][i]
            print(i,item["service"],sorted(item["before"]),sorted(item["answers"]),flush=True)
            for k in [0,1]:
                y=bundle[2][i][k]
                for v in ["C","X"]:
                    idx=y[v][0];u=raw[idx]["text"]
                    print(k,v,int(parsed[idx][1] is not None),clean(u).replace("\n"," ")[:160])
        for v in ["C","X"]:
            idxs=[i for y in bundle[2] for k in (0,1) for i in y[k][v]]
            print(v,Counter(raw[i]["text"].split(" ")[0][:40] for i in idxs).most_common(6),
                  "stopped",sum(raw[i]["stopped"] for i in idxs),"special",sum(raw[i]["special"] for i in idxs),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
