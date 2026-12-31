"""Replay all endpoints, circularity checks, and independent moment formulas."""
import gzip,json,sys,os
from pathlib import Path
from math import comb
from fractions import Fraction as Q
from rank2.shape_study import GROUPS,CASES,CAPS,releases
from rank2.shape import verify,verify_diagnosis,monotone_moments,full_list,variation
from rank2.source_transfer import ROOT,sha

def run(job,name):
    base=ROOT/'.bench/rank2'/job
    archive=ROOT/f'rank2/evidence/census/{name}_census.json'
    p=base/f'{name}_shape.json'
    result=json.loads(p.read_text())
    data=json.loads(archive.read_text())
    assert result['job']==job and result['name']==name and result['source']==sha(archive)
    assert result['code']==sha(ROOT/'rank2/shape_study.py')
    assert result['shape'] in {sha(ROOT/'rank2/shape.py'),'b3e33fb8f56a4f35aaa60459206ae60f3dc1b5ddd75468ceeb279f8b777f3472'}
    assert set(result['records'])==set(CASES)
    t=data['t']
    checked=0;empty=0;endpoints=0
    for kind,case in result['records'].items():
        block=base/f'{name}_{kind}.json.gz'
        assert sha(block)==case['sha']
        proofs=json.loads(gzip.decompress(block.read_bytes()))
        assert len(proofs)==len(case['rows'])==data['j']
        for a,(proof,rec) in enumerate(zip(proofs,case['rows'])):
            assert rec['model']==data['models'][a] and a==rec['a']
            x=[Q(int(i),int(data['exact_den'])) for i in data['exact_num'][a]]
            y=[sum(c*comb(t-i-1,k-1) for i,c in enumerate(x))/comb(t,k) for k in range(1,t+1)]
            assert list(map(float,y))==data['utility'][a]
            observed=variation(x)
            assert str(observed)==rec['variation']
            span=releases(t,y,kind,Q(str(data['bands']['global_max'][0])))
            minv=verify_diagnosis(t,span,proof['minimum'])
            assert minv<=observed and str(minv)==rec['minimum']
            assert set(proof['shapes'])==set(rec['shapes'])
            for tag,v in rec['shapes'].items():
                cap=observed if tag=='actual' else CAPS[tag]
                b=verify(t,span,cap,proof['shapes'][tag])
                assert bool(b)==v['compatible']==(cap is None or minv<=cap)
                assert v['contains_profile']==(cap is None or observed<=cap)
                if kind=='pair':
                    if tag=='monotone':assert b==monotone_moments(t,y[0],y[1])
                    assert full_list(t,y[0],y[1],cap)==(b[t] if b else None)
                checked+=1
                if not b:empty+=1;continue
                assert set(b)==set(range(2,t+1))
                assert v['lo']==[float(l) for l,h in b.values()] and v['hi']==[float(h) for l,h in b.values()]
                radius=[float((h-l)/2) for l,h in b.values()]
                assert max(radius)==v['worst'] and radius[-1]==v['end']
                loss=max([Q(0)]+[max(l-y[k-1],y[k-1]-h) for k,(l,h) in b.items()])
                assert (loss==0)==v['covers'] and float(loss)==v['max_miss']
                assert not loss or not v['contains_profile']
                endpoints+=2*len(b)
    print(name,checked,empty,endpoints,flush=True)
    return dict(source_job=job,sha=sha(p),settings=checked,incompatible=empty,endpoints=endpoints)

if __name__=='__main__':
    for arg in sys.argv[1:]:
        key,job=arg.split('/')
        report={n:run(job,n) for n in GROUPS[key]}
        d=dict(job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),shape=sha(ROOT/'rank2/shape.py'),records=report)
        (Path(os.environ['RANK_PRIVATE'])/f'{key}_audit.json').write_text(json.dumps(d,indent=2)+'\n')
