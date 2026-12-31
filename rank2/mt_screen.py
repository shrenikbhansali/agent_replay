"""Eligibility only. Mask score values, keep missingness, coverage and domain counts."""
from collections import Counter,defaultdict
import json,os,tarfile
from pathlib import Path
from rank2.mt_stage import ROOT,DATA,sha
from rank2.decision import save
STAGE=ROOT/'rank2/evidence/mt_stage.json'
MT=ROOT/'.bench/rank2'
def checkstage():
    z=json.loads(STAGE.read_text())
    assert z['program']==sha(ROOT/'rank2/mt_stage.py')
    path=MT/z['job']
    for name,val in z['inventory'].items():
        assert (path/name).stat().st_size==val['size'] and sha(path/name)==val['sha']
    return path,z

def extra(stage):
    g=json.loads(STAGE.read_text())
    arc=DATA/'mtme.tar.gz';assert g['source']==sha(arc)
    extra={}
    with tarfile.open(arc,'r|gz') as tar:
        for m in tar:
            s=m.name.split('/')
            if not(m.isfile() and len(s)==4 and s[:3]==['mt-metrics-eval-v2','wmt25','human-scores']
                    and s[3].endswith('.esa-human1.seg.score')):continue
            path=stage.joinpath(*s[1:])
            path.parent.mkdir(exist_ok=True,parents=True)
            with tar.extractfile(m) as inp,path.open('xb') as out:out.write(inp.read())
            extra[str(path.relative_to(stage))]=sha(path)
    return extra

def mask(p,n):
    a=defaultdict(list)
    with p.open('rb') as f:
        for line in f:
            name,v=line.split()
            a[name.decode()].append(v.lower() not in (b'none',b'nan',b'inf',b'+inf',b'-inf'))
    assert set(map(len,a.values()))=={n},(p.name,n,set(map(len,a.values())))
    return a

def report(d,human):
    f=human.name;lp=f.split('.')[0]
    docs=[s.split()[:2] for s in (d/'documents'/f'{lp}.docs').read_text().splitlines()]
    n=len(docs);sys=sorted(p.stem for p in (d/'system-outputs'/lp).glob('*.*') if not p.name.startswith('ref'))
    a=mask(human,n)
    available=sorted(s for s in sys if s in a and any(a[s]))
    def slots(i):return tuple(s for s in available if a[s][i])
    b=[slots(i) for i in range(n)];nby=Counter(b)
    z=dict(year=d.name,name=f,rows=n,docs=len(set(doc for domain,doc in docs)),
        domains=Counter(domain for domain,doc in docs),systems=sys,
        rated={s:sum(x) for s,x in a.items()},counts=Counter(map(len,b)),
        patterns=len(nby),main=[dict(systems=x,n=c,docs=len(set(doc for (dom,doc),v in zip(docs,b) if v==x)))
                        for x,c in nby.most_common(5)],metrics={})
    for path in sorted((d/'metric-scores'/lp).glob('*.seg.score')):
        m=mask(path,n)
        holes=sum(sum(s not in m or not m[s][i] for s in x) for i,x in enumerate(b))
        z['metrics'][path.name[:-10]]=holes
    print(d.name,f,n,len(available),z['counts'],len(nby),sum(x==0 for x in z['metrics'].values()),flush=True)
    return z
def main():
    where=Path(os.environ['RANK_PRIVATE'])
    d,g=checkstage()
    x=extra(where)
    save(where/'mt_more.json',x)
    print('staged extra files',len(x))
    result={}
    for year in ('wmt23','wmt24','wmt25'):
        for human in sorted((d/year/'human-scores').glob('*.seg.score'))+sorted((where/year/'human-scores').glob('*.seg.score')):
            if '.da-sqm.' in human.name:continue
            result[year+'/'+human.name]=report(d/year,human)
    save(where/'mt_screen.json',dict(job=os.environ['SLURM_JOB_ID'],stage=sha(STAGE),program=sha(Path(__file__)),
            extra=x,panels=result))
if __name__=='__main__':main()
