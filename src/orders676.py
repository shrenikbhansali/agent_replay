"""Resample repeated probes after averaging each response over the six checkpoints and three curricula."""
import sqlite3,os,sys,itertools,collections
import trend564 as tr
from trend564 import ROOT,Path,hx,sha,put,load,write,sheet,np,FIELDS,DS
OUT=ROOT/'results/program/676'
def main():
    attributes,_=tr.truth()
    cases={d:tr.axis(d)for d in DS}
    first=tr.plans(attributes,cases);second=tr.plans(attributes,cases,True)
    data={d:{}for d in DS};refs={};frame=None;stats=[];effects=[];sensitivity=[]
    for o in 'IBR':
        loc=tr.OUT/'olmo7/bank1'/o/('UGEN'if o=='I'else'UG')
        p=loc/'verified.json';refs[o]=sha(p);z=load(p)
        for k,digest in z['files'].items():assert sha(loc/(k+'.csv'))==digest
        if frame is None:frame=z['frames']
        else:assert z['frames']==frame
        population=sheet(loc/'per_goal.csv');report=sheet(loc/'summary.csv')
        for d in DS:
            for arm in ('start','T','G','U'):
                part=[r for r in population if r['arm']==arm and r['domain']==d]
                assert [r['case']for r in part]==cases[d]
                mat=np.array([[float(r[f])for f in FIELDS]for r in part])
                [target]=[r for r in report if r['arm']==arm and r['domain']==d and r['stage']=='mean']
                assert np.allclose(mat.mean(0),[float(target[k])for k in FIELDS])
                name=arm if arm in ('T','start')else arm+o
                assert np.array_equal(data[d].setdefault(name,mat),mat)
    for d in DS:
        for arm in ('G','U'):
            data[d][arm]=np.mean([data[d][arm+o]for o in 'IBR'],axis=0)
        for o in 'IBR':data[d]['diff'+o]=data[d]['G'+o]-data[d]['U'+o]
    pairs=[('G','U'),('G','start'),('U','start'),('G','T'),('U','T')]
    for o in 'IBR':
        pairs.extend([('G'+o,'U'+o),('G'+o,'start'),('U'+o,'start')])
    for o,r in itertools.combinations('IBR',2):
        for v in ('G','U','diff'):pairs.append((v+o,v+r))
    stats=tr.totals(data,'mean')
    effects=tr.differences(data,pairs,first,'mean')
    sensitivity=tr.differences(data,pairs,second,'mean','level')
    for r in effects:
        if r['domain']=='mean'and r['metric']=='win':
            print(r['contrast'],*(round(100*r[k],3)for k in ('estimate','lo','hi')))
    OUT.mkdir(exist_ok=False,parents=True)
    print('verified',put(OUT/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],sources=refs,frame=frame,resamples=tr.K,
          code={p.name:sha(p)for p in map(Path,[__file__,tr.__file__])},
          files={k:write(OUT/(k+'.csv'),v)for k,v in dict(averages=stats,effects=effects,sensitivity=sensitivity).items()})))
if __name__=='__main__':
    os.umask(0o077);main()
