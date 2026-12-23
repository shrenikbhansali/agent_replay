"""Exercise the complete matching and training logic on artificial masks, without fitting."""
import sys,sqlite3
import inherit1093 as task
from inherit1093 import t,w,d,q,c,paired
def main(m):
    f=w.context(m,"107201","Cold")[0]
    rows=t.grid(f)
    def fake(l):
        patterns=[[1,0,0,1],[0,1,1,0],[1,1,1,1],[1,1,1,0],[0,0,1,1],[0,1,1,1]]
        mask=[pattern for j in range(1024) for pattern in patterns[(j+l)%len(patterns)]]
        return dict(approve=mask,keys=[d.intended(*r) if k else "" for k,r in zip(mask,rows,strict=True)],
            strings=[d.truth(*r) if k else None for k,r in zip(mask,rows,strict=True)],model="sim"+str(l))
    records,meta=paired.compare(f,fake(0),fake(1))
    tk=q.r.CachedSize(c.get_tokenizer(m))
    for subset in ("Swatch","Joint","Strict"):
        a=subset+"_Left"
        steps,info,pack=task.prep(tk,f,records,"107301",a)
        print("simulated",m,subset,info["n"],info["changed"],task.l.summarize(steps),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
