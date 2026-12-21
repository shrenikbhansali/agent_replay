"""Recompute the appendix tables using the fixed 272 estimates. No per-question selection."""
import csv,math,re
from pathlib import Path
from statistics import mean
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'skills'/'api'
DOC=ROOT/'paper'/'skill'
PRACTICE={'visible':'Single, shown','mix':'Single, mixed','pair':'Paired, mixed','blind':'Paired, hidden','target':'Paired, adaptive'}
def rows(m,tag,what):
    with (OUT/f'test272_confirm_{tag}_m{m}_{what}.csv').open()as f:
        return list(csv.DictReader(f))
def key(s):return tuple(s[k]for k in ('policy','subset','metric'))
def regime(job):return re.fullmatch(r'api268_olmo[17]_(\w+)_[0-9]+_[ab][0-3]',job).group(1)
def emit(name,blocks):
    out=[]
    for k,ls in enumerate(blocks):
        if k:out.append(r'\midrule')
        for cells in ls:
            assert len(cells)==len(blocks[0][0])
            out.append(' & '.join(cells)+r'\\')
    (DOC/('controls_'+name+'.tex')).write_text('\n'.join(out)+'\n')
def main():
    online=[];allocation=[];probes=[];use=[]
    for m in (1,7):
        for z in [online,allocation,probes,use]:z.append([])
        d={key(s):s for s in rows(m,'main','summary')}
        pri=rows(m,'primary','summary')
        # Full and primary arrays may induce floating-point differences in reductions.
        assert all(all(math.isclose(float(d[key(s)][x]),float(s[x]),abs_tol=1e-9)for x in s if x not in ('policy','subset','metric'))for s in pri)
        runs=rows(m,'main','audit')
        cost=rows(m,'main','cost')
        assert len(runs)==20 and all(float(r['max_res'])<1e-8 for r in runs)
        for name,label in PRACTICE.items():
            def score(k):return float(d[name,'all',k]['mean'])
            def perf(items):return ['%.2f'%(100*score(k))for k in items.split()]
            prefix=[str(m)+'B',label]
            train=[s for s in runs if regime(s['job'])==name]
            assert len(train)==4 and all(s['attempts']=='2764'and s['cases']=='1321'for s in train)
            def avg(k):return mean(float(s[k])for s in train)
            assert avg('passed')==sum(avg('passed_'+str(i))for i in range(4))
            online[-1].append(prefix+['%.1f'%(100*avg('passed_'+str(i))/691)for i in range(4)]+
                          ['%.1f'%(100*avg('passed')/2764),'%.1f'%avg('stored')]+perf('none twopages'))
            allocation[-1].append(prefix+perf('pick shuffle cold_cross rare_cross independent frozen_joint joint tworeads'))
            probes[-1].append(prefix+perf('none_gap random_gap fill_gap address net fill_apart pagecache_apart pagecache_together'))
            def spent(pol,k):
                t=[s for s in cost if regime(s['job'])==name and s['policy']==pol]
                assert len(t)==4 and abs(mean(float(s['success'])for s in t)-score(pol))<1.e-9
                return mean(float(s[k])for s in t)
            use[-1].append(prefix+['%.2f'%spent(pol,k)if k in ('retrieval','new_pages')else '%.1f'%spent(pol,k)
                for pol in ['rare_cross','joint']for k in ('new_pages','retrieval','input','generated')])
        print('verified',m,len(pri),len(d))
        for p in ('pair--visible','target--pair','blind--pair'):
            for k in ('none','net','joint','twopages'):
                print(m,p,k,' '.join('%.3f'%(float(d[p,'all',k][r])*100)for r in ('mean','lo','hi')))
    for n,z in zip(('online','choices','probes','use'),(online,allocation,probes,use)):emit(n,z)
if __name__=='__main__':main()
