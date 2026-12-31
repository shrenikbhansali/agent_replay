"""Audit availability of second independent human and canary exclusions, without looking at ratings."""
from collections import Counter,defaultdict
import json,os,tarfile
from pathlib import Path
from rank2.mt_screen import ROOT,STAGE,MT,DATA,sha,save,mask,checkstage

SCREEN=ROOT/'rank2/evidence/mt_screen.json'
def extra(where,z):
    arc=DATA/'mtme.tar.gz';assert z['source']==sha(arc)
    added={};found=Counter()
    with tarfile.open(arc,'r|gz') as tar:
        for m in tar:
            s=m.name.split('/')
            if not(m.isfile() and len(s)==4 and s[:3]==['mt-metrics-eval-v2','wmt25','human-scores']
                    and s[3].endswith('.seg.score')):continue
            found[s[-1].split('.',1)[1]]+=1
            if not s[3].endswith(('.esa-human2.seg.score','.esa-human3.seg.score','.esa.seg.score')):continue
            path=where.joinpath(*s[1:])
            path.parent.mkdir(exist_ok=True,parents=True)
            with tar.extractfile(m) as inp,path.open('xb') as out:out.write(inp.read())
            added[str(path.relative_to(where))]=sha(path)
    return dict(files=added,types=found)
def main():
    where=Path(os.environ['RANK_PRIVATE'])
    d,source=checkstage()
    z=json.loads(SCREEN.read_text())
    assert z['stage']==sha(STAGE)
    out=extra(where,source);print(out['types'])
    save(where/'extra.json',out)
    rec={}
    for name,info in z['panels'].items():
        year,fn=name.split('/');lp=fn.split('.')[0];n=info['rows']
        f=d/year/'human-scores'/fn
        if not f.exists():
            f=MT/z['job']/year/'human-scores'/fn
            assert sha(f)==z['extra'][f'{year}/human-scores/{fn}']
        path=d/year
        docs=[s.split() for s in (path/'documents'/f'{lp}.docs').read_text().splitlines()]
        h=mask(f,n)
        raters=[h]
        if 'human1' in fn:
            alt=where/year/'human-scores'/fn.replace('human1','human2')
            if alt.exists():raters.append(mask(alt,n))
        sys=[s for s in info['systems'] if s in h and any(h[s])]
        idx=[i for i in range(n) if all(h[s][i] for s in sys)]
        common=[i for i in idx if all(s in human and human[s][i] for human in raters for s in sys)]
        usable=[i for i in common if docs[i][0]!='canary']
        # Keep only non-reference metric eligibility flags. All scores stay hidden.
        all_ok=defaultdict(list);missing={}
        for g in sorted((path/'metric-scores'/lp).glob('*.seg.score')):
            m=mask(g,n)
            miss=[s for s in sys if not(s in m and all(m[s][i] for i in usable))]
            if miss:missing[g.name]=miss
            else:all_ok['available'].append(g.name)
        k=dict(n=len(idx),annotators=len(raters),both=len(common),eligible=len(usable),
                docs=len(set(docs[i][1] for i in usable)),systems=sys,missing=missing,
                domains=Counter(docs[i][0] for i in usable))
        print(name,k['annotators'],k['n'],k['both'],k['eligible'],k['docs'],len(missing))
        rec[name]=k
    save(where/'mt_secondary.json',dict(job=os.environ['SLURM_JOB_ID'],source=sha(SCREEN),code=sha(Path(__file__)),
        extra=out,panels=rec))
if __name__=='__main__':main()
