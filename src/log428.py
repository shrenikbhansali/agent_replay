"""One private bit per attempted complete plan. No development scoring, secret coins stay separate."""
from release428 import HERE,ROOT,REPS,RATES,get,read,write,sha,menu_path,pub,label,approved
from structlaw import truth
from collections import Counter
import os,secrets,numpy as np
VAULT=ROOT/'.bench'/'duel428'
def run(a):
    v={m:get(m,a)for m in '71'}
    ids=v['7']['train'];assert ids==v['1']['train']
    count=Counter()
    for r in REPS:
        f=VAULT/f'{a}_{r}';f.mkdir(exist_ok=False,parents=True,mode=0o700)
        coins={u:secrets.randbelow(100)for u in ids}
        key=write(f/'coins.json',coins)
        receipts={}
        for m,z in v.items():
            for q in RATES:
                path=pub(m,a,r,q)
                assert not path.exists()
                col={u:'A'if coins[u]<q or z['menu'][u]['kind']=='only'else 'B' for u in ids}
                plans={u:z['menu'][u][col[u]]for u in ids}
                y=truth(z,plans,'stream')
                assert np.isin(y,[0.,1.]).all() and len(y)==len(ids)
                wins={u:col[u]for j,u in enumerate(ids)if y[j]}
                tag=label(m,a,r,q)
                rel=write(path,dict(wins=wins,tag=tag,public=sha(menu_path(m,a))))
                assert wins==approved(m,a,r,q,z)
                receipts[tag]=dict(hash=rel,n=len(y))
                count[m,q]+=len(wins)
        write(f/'receipt.json',dict(job=os.environ['SLURM_JOB_ID'],tape=key,files=receipts,source=sha(ROOT/'src'/'log428.py')))
    print('releases',a,len(REPS)*6,len(ids),{k:round(c/len(REPS),2)for k,c in count.items()},flush=True)
if __name__=='__main__':
    os.umask(0o077)
    for a in ('h','m'):run(a)

