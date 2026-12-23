"""Compare numerical diagnostics on two CPU families, including exact effective scalar weights."""
import sys,os,sqlite3
import numpy as np
import balance1034 as worker
from balance1034 import c,q,read,hx,r,u,l

def diff(a,b,path=""):
    if a==b:return
    if isinstance(a,dict) and isinstance(b,dict):
        assert set(a)==set(b)
        for k in a:diff(a[k],b[k],path+"/"+k)
    elif isinstance(a,list) and isinstance(b,list) and len(a)==len(b) and len(a)>0 and type(a[0]) in (float,int):
        x,y=map(np.asarray,(a,b))
        print(path,len(a),float(np.max(abs(x-y))),int((x!=y).sum()),int((x.astype('f')!=y.astype('f')).sum()))
    else: print(path,str(a)[:72],str(b)[:72])
def main(job,m,s,a):
    b,w,book,source,src,sig=worker.context(m,s,a)
    folder=c.folder(1034,m,s,a,job);z=read(folder/"sealed.json")
    assert z["sig"]==sig and z["job"]==job and z["hashes"]==r.assets(folder,True)
    tk=q.r.CachedSize(c.get_tokenizer(m))
    rows,ev,info,details=worker.prep(tk,b,book,source,src,m,s,a)
    old=z["details"]
    diff(old,details)
    base,items,meta=worker.r0.design(tk,b,book,source,m,s)
    coeff=np.asarray(old["exposure"]["coeff"],float)
    center=np.asarray(u.specific(items,"Four","I"))
    mine=worker.allocate(items,np.asarray(src["loss"],float),a)[0]
    logs=center+coeff[:,None]*worker.SIG
    used=u.arrange(base,logs)
    print("rehash",hx(used)==old["step_hash"],"bill",l.summarize(used)=={k:z["bill"][k] for k in l.summarize(used)},
          "max",np.max(abs(mine-logs)),"changed float32",np.sum(mine.astype("f")!=logs.astype("f")),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
