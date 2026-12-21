"""Independent re-verification for 864, retaining the original GPU code and execution digests."""
import sqlite3,sys,os,time,math,statistics
import read864 as raw
from read864 import source,ROOT,Path,load,sha,put,hx,stream,t,panel,trie
OUT=ROOT/'results/program/864v'
def dest(m,h):return OUT/m/h
def access(m,h):
    root=dest(m,h);p=root/'checked.json';z=load(p)
    values,receipt,digest=raw.get(m,h,z['job']);cert=load(source.loc(m))
    assert digest==z['sealed']and z['check']!=z['job']and receipt['models']==cert['models'][h]
    assert z['code']==sha(Path(__file__))and z['decision']==sha(root/'bits.json')
    out=raw.predict(values,cert['info'][h[0]]['index'])
    assert out==load(root/'bits.json')and hx(out)==receipt['estimate']
    return out,sha(p)
def validate(j,m,h,tr):
    job=os.environ['SLURM_JOB_ID'];start=time.monotonic()
    seq,tails,bins,meta=raw.protocol(m).inputs(tr,h[0]);tr.check()
    cert=load(source.loc(m));assert cert['info'][h[0]]==meta
    models=cert['models'][h]
    values,z,digest=raw.get(m,h,j)
    assert digest==sha(raw.home(m,h,j)/'sealed.json')and z['metadata']==hx(meta)
    assert z['models']==models and len(z['checks'])==2
    for nm,test in zip(('direct','reversed'),z['checks'],strict=True):
        assert nm==test['test']and test['checked']==200 and test['mean']<.1 and test['maximum']<.65
    for v in stream.CELLS:assert models[v]==source.adapter(m,h,v)
    out=raw.predict(values,meta['index'])
    assert hx(out)==z['estimate']
    for jv,rows in enumerate(values):
        def mass(q):return math.fsum(map(math.exp,q))
        assert all(0<mass(row)<=1.0001 for row in rows)
        d0=[math.fsum(rows[103+i][k]-rows[i][k]for i in range(3))/3 for k in range(50)]
        for k,u in enumerate(d0):
            assert abs(out['scores']['blank'][jv][k]-(u-statistics.median(d0)))<1e-10
            ix=[i+3 for i,x in enumerate(meta['index'])if x==k];assert len(ix)==2
            def logp(i):return rows[i][k]-math.log(mass(rows[i]))
            assert abs(out['scores']['prior'][jv][k]-sum(logp(i+103)-logp(i)for i in ix)/2)<1e-10
    first=raw.dest(m,h)/'checked.json';prev=None
    if first.is_file():
        old=load(first)
        assert old['sealed']==49 and old['job']==j and old['decision']==sha(first.parent/'bits.json')
        assert out==load(first.parent/'bits.json')
        prev=sha(first)
    d=dest(m,h);d.mkdir(exist_ok=False,parents=True)
    score=put(d/'bits.json',out)
    assert digest==sha(raw.home(m,h,j)/'sealed.json')and score==sha(d/'bits.json')
    saved=put(d/'checked.json',dict(job=j,check=job,sealed=digest,decision=score,prior=prev,code=sha(Path(__file__)),
          elapsed=time.monotonic()-start))
    assert access(m,h)==(out,saved)
    print('verified',m,h,saved,flush=True)
def run(m,*blocks):
    tr=panel.FixedSize(t.tokenizer(m))
    for b in blocks:
        h,j=b.split(',')
        validate(j,m,h,tr)
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])
