"""Post-review checks using published tables and exact LP proofs, no source scores."""
from pathlib import Path
import os,json,gzip
from fractions import Fraction as Q
from rank2.reader import cells,recommendation,decisions
from rank2.shape import intervals,verify,diagnose,verify_diagnosis
from rank2.acquire import ROOT,sha
E=ROOT/'rank2/evidence'
GRIDS=('powers','exchange','uniform','prefix')
TESTS=['0','.01','.05','.1','.25','.5','1','2','3','4','5']
def estimate(values,sel):
    return dict(n=len(sel),coverage={a:sum(Q(str(values[k-2]))<=Q(a)/100 for k in sel) for a in TESTS},
        counts={str(q):sum(Q(str(values[k-2]))<=q for k in sel) for q in [Q(0),Q(1,1000),Q(1,200),Q(1,100)]},
        max_pp=100*float(max(values[k-2] for k in sel)),mean_pp=100*float(sum(values[k-2] for k in sel)/len(sel)))
def run(name):
    f=E/'generators'/f'{name}_certification.json'
    z=json.loads(f.read_text());sub=z['panels'][name]['all']
    x=[[Q(int(v),int(sub['den'])) for v in row] for row in sub['x']]
    change=[sum(max(Q(0),b-a) for a,b in zip(row,row[1:])) for row in x]
    kset=set(range(2,33));sels={'all':sorted(kset)}
    for key,others in [('vs_powers',['powers','exchange']),('vs_uniform',['uniform','exchange']),
                      ('three',['uniform','exchange','powers']),('four',GRIDS)]:
        sels[key]=sorted(kset-set().union(*(z['grids'][j] for j in others)))
    info=dict(task=name,src=sha(f),models=sub['models'],change=list(map(str,change)),
        sets=sels,report={})
    g=info['report']
    print(name,'upward mass',list(map(float,change)))
    for key in GRIDS:
        p=E/'readers'/f'{name}_all_{key}.json.gz'
        assert sha(p)==sub['designs'][key]['proof']
        a=json.loads(gzip.decompress(p.read_bytes()));t=a['table'];n=len(t['models'])
        assert t['indices']==z['grids'][key] and n==len(x)
        r=decisions(t,a['proof'])
        observed=[Q(b['worst']) for b in r['chosen']]
        assert [float(v) for v in observed]==sub['designs'][key]['bounds']
        bands=[cells(t,j) for j in range(n)]
        minimum=[verify_diagnosis(32,s,diagnose(32,s)) for s in bands]
        assert all(lo is not None and lo<=hi for lo,hi in zip(minimum,change))
        record=dict(proof=sha(p),minimum=list(map(str,minimum)),calculations={})
        g[key]=record
        for cap in [None,Q(0),Q(1,20),Q(1,10),Q(1,5)]:
            tag='free' if cap is None else str(cap)
            if cap is not None and max(minimum)>cap:
                record['calculations'][tag]={'compatible':False,'true_profiles':False}
                continue
            if cap is None:v=observed
            else:
                bounds=[verify(32,s,cap,intervals(32,s,cap)) for s in bands]
                assert all(bounds)
                v=[Q(recommendation([b[k] for b in bounds],t['models'])['worst']) for k in range(2,33)]
                assert all(a<=b for a,b in zip(v,observed))
            item=dict(values=list(map(str,v)),compatible=True,true_profiles=cap is None or max(change)<=cap)
            item.update({s:estimate(v,idx) for s,idx in sels.items()})
            record['calculations'][tag]=item
        free=record['calculations']['free']
        assert free['all']['counts']==r['counts']
        mon=record['calculations']['0']
        print(key,free['all']['coverage'],free['vs_powers']['coverage']['.1'],
             free['three']['coverage']['.1'],mon.get('all',{}).get('coverage','inconsistent'))
    return info
if __name__=='__main__':
    path=Path(os.environ['RANK_PRIVATE'])/'sensitivity.json'
    z=dict(job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),reports=[
        run(n) for n in ['h7','h6','llama_gsm','llama_math']])
    path.write_text(json.dumps(z,indent=2)+'\n')
