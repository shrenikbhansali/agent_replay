"""Private independent random cut. Never print the cut size or the count of validation attempts."""
from split432 import ROOT,OUT,PUB,SEEDS,WAYS,read,write,sha,load,release,pairs,codes,fixed
from pair423 import panel
from log423 import price
from queryoracle import lookup,checks
import secrets,os,sys
VAULT=ROOT/'.bench'/'pending432'
def record(k,v,t,x):
    m=v['menus'];ids=v['stream'];path=VAULT/str(k)
    path.mkdir(exist_ok=False,parents=True,mode=0o700)
    J={u:[secrets.randbelow(3)-1,secrets.randbits(1)]for u in ids if len(m[u]['pair'])==2}
    assert len(J)==3605
    tape=write(path/'tape.json',J)
    wins={a:{}for a in WAYS};rec=[]
    for u in ids:
        candidates=m[u]['pair']
        if not candidates:continue
        i,h=J.get(u,(0,0))
        if i==-1:continue
        j=candidates[i];y=price(u,j,t,x)
        rec.append([u,j,y])
        if y:
            wins['all'][u]=j
            if h==0:wins['half'][u]=j
    sig=write(path/'pilot.json',rec)
    rel={}
    for a in WAYS:
        out=release(k,a);assert not out.exists()
        rel[a]=write(out,dict(menus=sha(PUB),study=432,run=k,way=a,files=codes(),wins=wins[a]))
        b=load(k,a)
        print('released',a,k,rel[a],len(b.A),sum(u in b.A for u in pairs(b)),flush=True)
        for tag in ('full','f0','f1'):
            A,V=fixed(b,tag);print(a,k,tag,len(A),len(V),flush=True)
    write(path/'receipt.json',dict(study=432,run=k,job=os.environ['SLURM_JOB_ID'],tape=tape,pilot=sig,
          rel=rel,files=checks('7',6),src={p:sha(ROOT/'src'/p)for p in ('log432.py','log423.py')}))
if __name__=='__main__':
    os.umask(0o077);v=read(PUB)
    assert v==panel()
    t,x=lookup('7',6)
    for k in SEEDS:record(k,v,t,x)

