"""Isolated assignment and single-verdict service. No models or development calls."""
from pair423 import ROOT,OUT,SEEDS,read,write,sha,load,panel,inputs,pairs,mark,fold,fixed
from queryoracle import lookup,checks
import secrets,os,sys,collections
VAULT=ROOT/'.bench'/'pair423'
def price(u,j,t,x):
    a,q=t[u],x[u][j];assert q is not None
    return int(a is not None and q[a[0]]==a[1])
def create(seed,v,t,x):
    m=v['menus'];ids=v['stream']
    pub,out=inputs(seed);path=VAULT/str(seed)
    assert not out.exists()
    path.mkdir(exist_ok=False,parents=True,mode=0o700)
    bits={u:secrets.randbits(1)for u in ids if len(m[u]['pair'])==2}
    # Keep the entire record and its commitment out of the release.
    sig=write(path/'tape.json',bits)
    rec=[];A={}
    for u in ids:
        idx=m[u]['pair']
        if idx:
            j=idx[bits.get(u,0)];y=price(u,j,t,x)
            rec.append([u,j,y])
            if y:A[u]=j
    assert len(rec)==len({row[0]for row in rec})
    serv=write(path/'service.json',rec)
    rel=write(out,dict(menus=sha(pub),wins=A,study=423,run=seed))
    write(path/'receipt.json',dict(run=seed,job=os.environ['SLURM_JOB_ID'],tape=sig,service=serv,
         files=checks('7',6),release=rel,code=sha(ROOT/'src'/'log423.py')))
    b=load(seed)
    print('release',seed,rel,len(rec),len(A),sum(u in A for u in pairs(b)),flush=True)
    for tag in ('full','f0','f1'):
        a,v=fixed(b,tag);print(tag,len(a),len(v),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    pub=read(OUT/'menus.json')
    assert pub==panel()
    t,x=lookup('7',6)
    for k in SEEDS:create(k,pub,t,x)

