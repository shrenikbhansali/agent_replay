"""Produce, verify and commit decisions before any withheld budget is evaluated."""
from pathlib import Path
from fractions import Fraction as Q
import json,os,sys,gzip
from rank2.reader import decisions,interval
from rank2.generator_plan import sha,AIMS,ROOT
TABLES=ROOT/'rank2/evidence/generators/dyadic.json'
LOCK=ROOT/'prereg/rank2_generators_dyadic.json'
PROOF=ROOT/'rank2/evidence/generators/reader_proof.json.gz'
def generate():
    assert not LOCK.exists()
    out=Path(os.environ['RANK_PRIVATE'])
    z=json.loads(TABLES.read_text())
    assert z['plan']==sha(AIMS)
    forecasts={};proof={}
    for name,q in z['panels'].items():
        forecasts[name]={};proof[name]={}
        for role,table in q['tables'].items():
            rec=interval(table)
            proof[name][role]=rec
            forecasts[name][role]=decisions(table,rec)
        print('proposed',name,len(forecasts[name]),flush=True)
    raw=(json.dumps(proof,sort_keys=True,separators=(',',':'))+'\n').encode()
    (out/PROOF.name).write_bytes(gzip.compress(raw,mtime=0))
    result=dict(job=os.environ['SLURM_JOB_ID'],dyadic=sha(TABLES),reader=sha(ROOT/'rank2/reader.py'),
                proof=sha(out/PROOF.name),decisions=forecasts)
    (out/LOCK.name).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    check(out/LOCK.name,out/PROOF.name,True)
def check(lock=LOCK,proof=PROOF,full=True):
    z=json.loads(TABLES.read_text())
    r=json.loads(lock.read_text())
    assert r['dyadic']==sha(TABLES) and r['reader']==sha(ROOT/'rank2/reader.py') and r['proof']==sha(proof)
    w=json.loads(gzip.decompress(proof.read_bytes()))
    assert set(z['panels'])==set(r['decisions'])==set(w)
    for name,q in z['panels'].items():
        assert set(q['tables'])==set(r['decisions'][name])==set(w[name])
        for role,table in q['tables'].items():
            pred=r['decisions'][name][role]
            if full:assert pred==decisions(table,w[name][role])
            assert len(pred['chosen'])==31 and table['indices']==[2,4,8,16,32]
            if role==('all' if name.startswith('h') else 'deployment'):
                print(name,role,pred['common'],pred['counts'],max(float(Q(c['worst'])) for c in pred['chosen']))
    return r
if __name__=='__main__':
    if len(sys.argv)==1:generate()
    elif sys.argv[1]=='check':check()
    else:
        out=ROOT/'.bench/rank2'/sys.argv[1]
        check(out/LOCK.name,out/PROOF.name,False)
