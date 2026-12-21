"""Independent rendering-only check for the fresh access and order interventions."""
import sqlite3,sys,os,collections
from pathlib import Path
import replicate746 as rep
from replicate746 import ROOT,hx,sha,put,load,t,gen,panel
def run(m):
    p=rep.pins(m)
    certificate=load(rep.loc(m));assert certificate['sig']==p
    tr=panel.FixedSize(t.tokenizer(m))
    bags={}
    for v in 'AO':
        a=rep.config(m,v+'1','X1')
        msgs,links=rep.questions(a,3)
        keys=list(msgs)
        tok=tr([gen.chat(tr,msgs[k])for k in keys],add_special_tokens=False).input_ids
        sequences=dict(zip(keys,tok,strict=True))
        assert dict(msgs=hx(msgs),links=hx(links),n=len(msgs),tokens=sum(map(len,tok)))==certificate['read'][v]
        plus=set();minus=set();diff=0
        for key,record in links.items():
            x=sequences[record['full']];y=sequences[record['blank']]
            assert x!=y
            diff+=1
            assert bags.setdefault(key,hx(x))==hx(x)
            f,g=collections.Counter(x),collections.Counter(y)
            if v=='O':assert f==g
            plus.add(hx(sorted((f-g).items())));minus.add(hx(sorted((g-f).items())))
        assert diff==1169 and len(plus)==len(minus)==1
        print(m,v,diff,len(plus),len(minus),flush=True)
    tr.check();assert rep.pins(m)==p
    return sha(rep.loc(m))
if __name__=='__main__':
    os.umask(0o077)
    models=['olmo7','olmo1','olmo13','zd']
    receipts={m:run(m)for m in models}
    print('verified',put(ROOT/'results/program/750/checked.json',dict(job=os.environ['SLURM_JOB_ID'],source=sha(Path(__file__)),verified=receipts)))
