"""Check all pointwise threshold counts from the saved estimates and certificates."""
from histogram_check import Panel,records,MATERIAL,HERE,Q,PROOFS,classify
from coverage_counts import DEST
from itertools import accumulate
import json,gzip,sys

def check(create=False):
    assert __debug__
    target=HERE/'point_proofs.json.gz'
    def data(p):return json.loads(gzip.decompress(p.read_bytes()))
    widths=json.loads((HERE/'widths.json').read_bytes())
    source=data(MATERIAL);orig=[data(DEST),data(PROOFS)]
    proof=[{},{}] if create else data(target)
    extend=None
    if create:from derive import derive as extend
    result=[0]*2
    for tag,_,p in records():
        for id in [0,1]:
            panel=Panel(p,source[tag]['powers'])
            if id==0:
                s=sum(panel.c);cap=panel.c[0]
                panel.c=[min(cap,max(0,s-i*cap)) for i in range(panel.t)]
                panel.prefix=list(accumulate(panel.c))
            before=orig[id][tag]
            saved=proof[id].setdefault(tag,{}) if create else proof[id][tag]
            assert not set(before)&set(saved)
            entries={**before,**saved}
            for k,(_,_,w) in widths[tag].items():
                panel.b=Q(str(w))
                flags,_=classify(panel,int(k),entries,extend)
                result[id]+=flags[-1]
            if create:saved.update({k:v for k,v in entries.items() if k not in before})
    print('Pointwise thresholds. Certified leads above observed-pair width with coverage, all counts',result)
    if create:
        with target.open('xb') as out:out.write(gzip.compress(json.dumps(proof,sort_keys=True).encode(),mtime=0))
    return result
if __name__=='__main__':check(sys.argv[1:]==['--create'])
