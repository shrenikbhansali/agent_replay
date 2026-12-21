"""Follow-up checks on frozen matched distinct News Commentary prompts."""
import numpy as np
from learned_service import (ROOT,REPORT,N,RESULT,COMMIT,LAUNCH,BASE,STREAMS,TASKS,RULES,
                          load,digest,restore,data,rows,check_launch,result_file)
import stats_io as io
from collections import defaultdict


def summarize():
    check_launch('validation',digest(COMMIT))
    report=load(RESULT)
    assert report['commit']==digest(COMMIT)
    for f,h in report['files'].items():assert digest(REPORT/(f+'.csv'))==h
    tbl=restore(BASE/'tables.npz',report['views'])
    checks,bills,times,arms,cases=[list(io.csv_rows(REPORT/f'{k}.csv'))for k in ['checks','billing','time','arms','cases']]
    variants=arms
    arms=[r for r in variants if r['variant']=='adjusted']
    assert len(variants)==72 and len(arms)==24
    # Overlaps are pairwise comparisons with distinct arms, not distinct rows.
    for k in ['repeat','overlap','anchor']:
        take=[r for r in checks if r['kind'].startswith(k)]
        print(k,'compared',sum(int(r['n'])for r in take),'changed',sum(int(r['changes'])for r in take),
              'largest score gap if recorded',max([float(r['gap'])for r in take if r['gap']],default=None))
    group=defaultdict(list)
    obs=defaultdict(int)
    for r in bills:
        paid=int(r['control'])==0 and r['stage']=='paid'
        key=(r['sid'],r['band'],RULES[int(r['arm'])]) if paid else None
        if key:group[key].append(r)
        what='repeat'if int(r['control'])else 'purchased'if paid else r['phase']
        obs[what]+=int(r['n'])
    assert len(group)==len(arms)==24 and len(times)==24 and len(cases)==24
    assert obs['missing']+sum(r['unique']for r in load(COMMIT)['records'].values())==12*3*N
    print('billed',dict(obs),'overall',sum(obs.values()))
    print('forward',sum(float(t['forward'])for t in times),'repeat',sum(float(t['repeat'])for t in times),
          'switch',sum(float(t['transition'])for t in times),'setup',sum(float(t['setup'])for t in times))
    records=[]
    for arm in variants:
        sid,band,method=arm['sid'],arm['band'],arm['method']
        rec=group[sid,band,method]
        assert sum(int(r['n'])for r in rec)==int(arm['cost'])<=N
        assert len(set(r['wave']for r in rec))==int(arm['batches'])
        if method=='fit':assert int(arm['cost'])==N and int(arm['batches'])<=4
        assert int(arm['j'])<=int(tbl[f'{sid}_{band}'][0].sum())
        for i,x in enumerate(tbl[f'{sid}_{band}'][1:],1):
            y=tbl[f'{sid}_{band}'][0]
            c,=[r for r in cases if r['sid']==sid and r['band']==band and int(r['side'])==i]
            assert int(c['t'])==int((y&~x).sum()) and int(c['u'])==int((x&~y).sum())
            assert abs(float(arm[f't{i}'])-int(c['t'])-float(arm[f'err{i}']))<1e-10
        records.append(dict(**arm,seconds=sum(float(r['seconds'])for r in rec),
                            useful=sum(int(r['tokens'])for r in rec),slots=sum(int(r['slots'])for r in rec),
                            padded=sum(int(r['padded'])for r in rec),ties=sum(int(r['ties'])for r in rec)))
    io.write('learned/service.csv',records)
    results=[]
    for k in ['all',*TASKS]:
        for a in RULES:
            use=[r for r in records if r['method']==a and (k=='all'or k==r['task'])and r['variant']=='adjusted']
            assert len(use)==(12 if k=='all'else 6)
            e=[float(r['err'+str(i)]) for r in use for i in (1,2)]
            def total(field):return sum(float(r[field])for r in use)
            pair=lambda field:[(float(next(q for q in records if q['method']=='quota'and q['variant']=='adjusted'and
                     q['sid']==r['sid']and q['band']==r['band'])[field])/float(r[field]))for r in use]
            d=dict(task=k,method=a,n=len(use),total=int(total('cost')),seconds=total('seconds'),
                   batch_mean=total('batches')/len(use),slots=int(total('slots')),tokens=int(total('useful')),
                   ties=int(total('ties')),exact_draws=sum(x==0 for x in e),half=sum(abs(x)>=.5 for x in e),
                   unit=sum(abs(x)>=1 for x in e),five=sum(abs(x)>=5 for x in e),maxerr=max(map(abs,e)),
                   wave_ratio=np.median(pair('batches')),time_ratio=np.median(pair('seconds')))
            results.append(d)
            if k=='all':print(d)
    io.write('learned/service_summary.csv',results)


if __name__=='__main__':summarize()
