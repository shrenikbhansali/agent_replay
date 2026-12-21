"""361. Use unchanged 358 LoRA learner, different verified lists. No teacher feature read."""
import messagelm as engine
from messagelm import args,ROOT,OUT,read,sha,expand,AREACODES
import numpy as np,sys
SETS={'x':['BR','RB','opt'],'y':['Bhalf','Rhalf','iid'],'z':['B_common','request']}
old=engine.scripts
def name(x):return f'practice361_{x.source}_{x.area}_{x.size}_{x.seed}_{x.tag}'
def scripts(x):
    return old(x)+[ROOT/'src'/p for p in ('quotalm.py','quota.py')]+[ROOT/'notes'/'361_quota_pre.md']
def planfile(a):return OUT/f'roles361_7_{a}.json'
def build(x):
    assert x.source=='7'
    [file]=(ROOT/'runs').glob(f'lists357_7_{x.area}_*/payload/approved.json')
    options=expand(AREACODES[x.area],read(file))
    f=planfile(x.area);c=read(f)
    assert sha(file)==c['archive']and c['files']['quota.py']==sha(ROOT/'src'/'quota.py')
    assert c['files']['361_quota_pre.md']==sha(ROOT/'notes'/'361_quota_pre.md')
    p=c['plans'];order=np.random.default_rng(x.seed).permutation(1536)
    kinds=np.array([int(m[0]==m[1])for u,m,n in options])
    out={}
    for k in SETS[x.tag]:
        ids=np.asarray(p[k],int)
        assert len(ids)==1536 and np.min(ids)>=0 and np.max(ids)<len(options)
        assert int(kinds[ids].sum())==c['counts'][k][0]
        items=[options[i]for i in ids[order]]
        out[k]=[dict(kind='pair',pairs=items[i:i+x.pairs],params=[[0.,0.,.5]]*x.pairs)for i in range(0,len(items),x.pairs)]
    for row in [('request','BR','iid','opt'),('B_common','RB'),('Bhalf','Rhalf')]:
        assert all(np.array_equal(kinds[p[k]],kinds[p[row[0]]])for k in row)
    return dict(data=out,archive=sha(file),lists=sha(f),n=len(options))
def run(x):
    engine.name=name;engine.scripts=scripts;engine.SETS=SETS;engine.build=build
    engine.run(x)
if __name__=='__main__':run(args('7',*sys.argv[1:]))
