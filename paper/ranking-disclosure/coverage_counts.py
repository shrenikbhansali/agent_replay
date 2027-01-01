"""Sharp threshold certificates for one extra scalar on the archived reports.

Run with no arguments to verify the supplied witnesses with integer arithmetic.
Optional --create prepares them from the report constraints using SciPy.
"""
from histogram_check import Panel,records,classify,MATERIAL,Q
from pathlib import Path
from itertools import accumulate
import gzip,json,sys
DEST=Path(__file__).resolve().with_name('coverage_proofs.json.gz')

def verify(proofs,extend=None):
    old=json.loads(gzip.decompress(MATERIAL.read_bytes()))
    results={}
    for tag,doc,p in records():
        panel=Panel(p,old[tag]['powers'])
        # Knowledge of C only: the first s coordinates total at most min(s*C,mu).
        u=sum(panel.c)
        cap=panel.c[0]
        assert cap==panel.n-p['class_counts'][0]
        panel.c=[max(0,min(cap,u-i*cap)) for i in range(panel.t)]
        assert sum(panel.c)==u
        panel.prefix=list(accumulate(panel.c))
        proof=proofs.setdefault(tag,{}) if extend else proofs[tag]
        for k in range(2,panel.t+1):
            if k in panel.grid:continue
            result,lo=classify(panel,k,proof,extend)
            results[tag,k]=result
        print(tag, len(proof),flush=True)
    assert len(results)==515
    totals=[sum(v) for v in zip(*results.values())]
    print('One additional scalar. Strict, >1pp risk, observed > band, certified among those, guaranteed > band:',totals)
    assert totals==[316,109,58,58,8]
    return results

if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['--create']:
        from derive import derive
        proof={}
        verify(proof,derive)
        with DEST.open('xb') as out:
            out.write(gzip.compress(json.dumps(proof,sort_keys=True,separators=(',',':')).encode(),mtime=0))
    else:
        assert len(sys.argv)==1
        verify(json.loads(gzip.decompress(DEST.read_bytes())))
