"""Validate the branch estimator against prior scores. No new branch is accessed."""
import sqlite3,csv,sys
import evidence761 as stats
from evidence761 import design,ROOT,load,sha,grade,src,frozen,np
def verify(m):
    d=ROOT/'results/program/741'/m/'B'
    lock=load(d/'checked.json')
    for k in ('cases','means'):assert lock['files'][k]==sha(d/(k+'.csv'))
    with (d/'means.csv').open()as f:
        expected={(q['group'],q['condition']):float(q['joint'])for q in csv.DictReader(f)}
    rows=[]
    branch=design.ARMS
    with (d/'cases.csv').open()as f:
        for x in csv.DictReader(f):
            if x['checkpoint']=='4':continue
            keep=dict(key=x['key'],api=x['api'],release=int(x['release']),source=int(x['source']),
                 incoming=int(x['installed']),empty=int(x['empty']),known=int(x['repeat']),stored=int(x['contains']))
            for v in design.VIEWS:
                for u,q in {'joint':'joint','method':'method','args':'arguments','valid':'valid','copied':'copied','inputs':'inputs','outputs':'outputs'}.items():
                    keep[v+'_'+u]=int(x[v+'_'+q])
            y=keep['D_joint']+2*keep['R_joint']
            rows.extend(dict(**keep,witness=y,state=y,arm=v)for v in ('before',)+branch)
    tab=stats.analyze(m,branch,rows)
    assert all(abs(r[p])<1e-9 for r in tab['effects']for p in ('value','lo','hi'))
    for r in tab['means']:
        key=r['group'].replace('incoming','new').replace('all','mixed')
        if key in ('mixed','earlier','new','mixed_novel','earlier_novel','new_novel'):
            for u in design.VIEWS:assert abs(expected[key,'B.'+u]-r[u])<1e-8
    assert all(z['count']==0 for z in tab['transitions']if z['before']!=z['after'])
    # Read the stored model's two views independently to verify the strict scorer.
    prior,_,reason=frozen.access(design.parent(m))
    ref={x['key']:x for x in rows if x['arm']=='before'and x['release']==4}
    truth=grade.tape()
    for k,g in truth.items():
        for v in design.VIEWS:
            r=prior[2]
            z=stats.score(r['proposals'][r['routes'][k][v]],g,{src.call(h)for h in src.memory(3)})
            for t in z:assert z[t]==ref[k][v+'_'+t],(t,k)
    print('verified',m,reason,len(rows),len(tab['effects']),len(ref),flush=True)
if __name__=='__main__':
    for b in ['olmo7','olmo1']:verify(b)
