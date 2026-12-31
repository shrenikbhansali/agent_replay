"""A report-only application to Wang et al. (2026), PickGap, Table 7.

https://arxiv.org/pdf/2612.02240v1#page=18
The numerical inputs are archived facts in hundredths of a percentage point.
We do not use their training data, code or response files.
"""
from fractions import Fraction as Q
import os,sys,json,gzip
from pathlib import Path
from rank2.shape import intervals,verify
from rank2.source_transfer import ROOT,sha

SOURCE='https://arxiv.org/pdf/2612.02240v1#page=18'
TASKS=['Math','Algorithm','AsyncHow']
MODELS=['OffsetBias','GRM','Sky-Llama','Sky-Qwen3','RB2']
GRID=[4,16,64]
VALUES=[
   [65,166,267,184,344,541,54,121,167],
   [73,138,67,151,237,382,26,54,375],
   [59,175,233,103,213,191,28,82,125],
   [29,77,200,238,422,605,5,21,83],
   [47,77,-67,174,280,446,29,111,208]]
def cases():
    for m,row in zip(MODELS,VALUES,strict=True):
        for a,name in enumerate(TASKS):
            yield name,m,row[3*a:3*(a+1)]
def span(y,tolerance):
    obs={1:(Q(1,2),Q(1,2))}
    for k,v in zip(GRID,y,strict=True):
        obs[k]=tuple(Q(1,2)+(Q(v,10000)+e)/2 for e in (-tolerance,tolerance))
    return obs
def results(r):
    b={k:(2*l-1,2*u-1) for k,(l,u) in r.items()}
    assert set(b)==set(range(2,65))
    pos=[k for k,(l,h) in b.items() if l>0 and k not in GRID]
    neg=[k for k,(l,h) in b.items() if h<0 and k not in GRID]
    return dict(positive=pos,negative=neg,lower={str(k):str(l) for k,(l,h) in b.items()},
                       upper={str(k):str(h) for k,(l,h) in b.items()})
def run(where):
    rec=dict(source=SOURCE,version='2612.02240v1',job=os.environ['SLURM_JOB_ID'],
      program=sha(Path(__file__)),table=7,observed=GRID,tolerance='1/10000',comparisons=[])
    data=[]
    for name,m,y in cases():
        h=span(y,Q(rec['tolerance']))
        p=intervals(64,h,cap=None)
        q=results(verify(64,h,None,p))
        rec['comparisons'].append(dict(task=name,model=m,printed_centipoints=y,**q))
        print(name,m,q['positive'],q['negative'],flush=True)
        data.append(p)
    p=where/'published.json.gz'
    p.write_bytes(gzip.compress(json.dumps(data,sort_keys=True,separators=(',',':')).encode(),mtime=0))
    rec['proof']=sha(p)
    (where/'published.json').write_text(json.dumps(rec,indent=2)+'\n')
    check(where)
def check(where):
    p=where/'published.json.gz'
    rec=json.loads((where/'published.json').read_text())
    assert rec['proof']==sha(p) and rec['program']==sha(Path(__file__)) and rec['source']==SOURCE
    assert rec['observed']==GRID and rec['tolerance']=='1/10000'
    data=json.loads(gzip.decompress(p.read_bytes()))
    n=0
    for obj,block,(name,m,y) in zip(rec['comparisons'],data,cases(),strict=True):
        q=results(verify(64,span(y,Q(1,10000)),None,block))
        assert obj==dict(task=name,model=m,printed_centipoints=y,**q)
        n+=len(q['positive'])+len(q['negative'])
    print('checked',len(data),'certified signs away from grid',n)
if __name__=='__main__':
    if len(sys.argv)>1:check(Path(sys.argv[1]))
    else:run(Path(os.environ['RANK_PRIVATE']))
