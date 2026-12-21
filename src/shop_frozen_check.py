"""308. Reconstruct each agent's observation stream and policy before grading."""
from shop_frozen import read,sha,ROOT,MODES,ARMS,Cache,scan,codes,Path,label,Browser
from shop_action import publication,traces
from shop_eval import run
import sys
def validate(m):
    w=Browser('dev')
    d=ROOT/'runs'/read(publication(label(m,'raw')))['info']['run']
    assert d.name.startswith('shop308_'+m+'_')
    meta=read(d/'done.json')
    assert meta['inputs']==w.sigs
    assert sha(d/'cache.json')==meta['raw']
    h=read(d/'hashes.json')
    for p in codes():assert h[p.name]==sha(p)==sha(d/'code'/p.name)
    vals=read(d/'cache.json')
    c=Cache(lambda texts:[vals[t]for t in texts]);names=[]
    for a in ARMS:
        n=label(m,a)
        assert meta['trace'][n]==sha(publication(n))
        assert scan(c,a,w)==read(traces(n))
        names.append(n)
    assert c.raw==vals
    for k,v in zip(c.stats,meta['costs'],strict=True):
        assert all(k[j]==v[j]for j in ('reason','charged','miss'))
    print('validated',m,len(vals),len(c.stats),flush=True)
    run(names)
if __name__=='__main__':validate(sys.argv[1])
