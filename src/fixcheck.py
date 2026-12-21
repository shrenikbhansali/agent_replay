"""372. Verify the first-to-second call transmission, training, controls and all generation."""
from panelverify import tokenizer,check,auditfiles,store,audit
from fixlm import ROOT,OUT,TRAIN,CONTROLS,METHODS,inputs,args,files,name,getdata,path,sha,read
from fixform import build,links
import sys
def stem(s):return 'verified_'+s
def manifest(s):return OUT/(stem(s)+'.json')
def deps(s):
    return files(s)+auditfiles()+[ROOT/'src'/'fixcheck.py']+sum([links(s,r)+[path(s,r)]for r in ('beg','own','fold')],[])
def verified(s):
    z=audit(OUT,stem(s))
    assert z['files']=={p.name:sha(p)for p in deps(s)}
    return z
def run(s):
    tok=tokenizer(s);body={};cost={}
    for r in ('beg','own','fold'):
        assert build(s,r)==read(path(s,r))
    for k in METHODS:
        rows,req=getdata(s,k)
        z,c,r=check(tok,s,name(s,k),args(s,k),files(s),rows,req,second=True,live=k=='live')
        assert r['inputs']=={p.name:sha(p)for p in inputs(s,k)}
        cost[k]=c
        for g,t in z.items():body[g+'.'+k]=t
    assert len({cost[k]['output']for k in TRAIN})==1
    for g in 'DM':assert len({cost[k]['generation'][g]['input']for k in METHODS if k!='blank'})==1
    store(OUT,stem(s),deps(s),body,cost,dict(size=s))
if __name__=='__main__':run(sys.argv[1])
