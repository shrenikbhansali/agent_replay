"""Identical games through three orders. Each room receives one shared bootstrap weight."""
import sqlite3,sys,os,itertools,collections
import trend564 as trend
from trend564 import ROOT,Path,hx,sha,put,load,write,sheet,np
OUT=ROOT/'results/program/675'
COHORTS='repeat new end'.split()
METRICS='win joint routine item place eligible composition verbatim selfavailable selfread copy inputs outputs at15 steps invalid calls missed falsewin'.split()
def data(mode,b):
    refs={};rows=[];charges=[]
    for i in '123':
        src=ROOT/'results/program'
        d=src/'667'/('olmo'+b)/i/'RM_VM'/'fixed'if mode=='first'else src/'674'/('olmo'+b)/i/'fixed'
        p=d/'checked.json';z=load(p);refs[i]=sha(p)
        for name,ref in z['files'].items():assert ref==sha(d/(name+'.csv'))
        a=z['args']
        assert a['m']=='olmo'+b and a['order']==i
        for x in sheet(d/'cases.csv'):
            assert x['order']==i
            for name in METRICS:x[name]=int(x[name])
            keys=[]
            if x['status']!='past':keys.append(x['status'])
            if x['stage']=='6'and x['status']!='repeat':keys.append('end')
            assert keys
            for cohort in keys:rows.append(dict(x,panel=cohort,arm=x['variant']+('+'if x['tag']=='live'else '-')))
        for v,job in a['fits'].items():
            q=src/'664'/a['m']/i/v/job/'checked.json'
            c=load(q)
            assert c['job']==job and len(c['charges'])==6
            refs[i+v]=sha(q)
            for s,val in enumerate(c['charges']):
                budget=val['budget']
                charges.append(dict(model=b,variant=v,order=i,stage=s+1,job=job,**{k:budget[k]for k in
                    ('slots','old','unique','examples','steps','inputs','outputs','padded','augmented','prior','identity','sequence')}))
    return rows,refs,charges
def effects(out,full):
    pairs={}
    for a in sorted(out):
        if a[-1]=='-':pairs[a[:-1]+' retrieval']=out[a[:-1]+'+']-out[a]
    for x,y in [('VM','RM')]+([('VL','RL'),('VX','RX'),('VX','VM'),('VL','VM'),('VL','VT'),
          ('VM','VA'),('VM','VP'),('VM','VS'),('VP','VS'),('VT','VA'),('VL','VX'),('RL','RM')]if full else []):
        for t in '-+':pairs[x+t+' vs '+y+t]=out[x+t]-out[y+t]
        pairs[x+' vs '+y+' interaction']=pairs[x+' retrieval']-pairs[y+' retrieval']
    if full:
        for x in ['VT','VL','VX','VP','VS']:
            pairs[x+'+ vs VM-']=out[x+'+']-out['VM-']
        for x in ['VT','VL','VA','VX','VP','VS']:
            pairs[x+'- vs VM-']=out[x+'-']-out['VM-']
    return pairs
def run(mode):
    assert mode in ('first','all')
    counts=[];contrasts=[];perorder=[];resources=[];metadata={}
    for b in '71':
        rows,metadata[b],bills=data(mode,b)
        resources+=bills
        for cohort in COHORTS:
            table=collections.defaultdict(dict)
            attr={}
            for r in rows:
                if r['panel']!=cohort:continue
                z=r['case'];key=r['arm']
                fields=(r['room'],r['composition'],r['goal'])
                assert attr.setdefault(z,fields)==fields
                assert (z,r['order'])not in table[key]
                table[key][z,r['order']]=r
            assert len(attr)==(192 if cohort=='repeat'else 504)
            for level in (['whole']if cohort=='repeat'else ['whole','familiar','novel']):
                ids=[k for k,(r,seen,g)in sorted(attr.items())if level=='whole'or seen==int(level=='familiar')]
                n=len(ids);rooms=[attr[k][0]for k in ids]
                weights,removed=trend.plan(rooms,10675)
                base=dict(model=b,panel=cohort,subset=level,n=n,rooms=len(set(rooms)),goals=len(set(attr[k][2]for k in ids)))
                wins={}
                for key,cells in sorted(table.items()):
                    raw=np.array([[[cells[k,i][f]for f in METRICS]for i in '123']for k in ids])
                    wins[key]=raw[:,:,0]
                    avg=raw.mean(axis=(0,1))
                    counts.append(dict(**base,arm=key,**dict(zip(METRICS,avg))))
                    for i in range(3):
                        perorder.append(dict(**base,arm=key,order=i+1,**dict(zip(METRICS,map(int,raw[:,i,:].sum(0))))))
                pairs=effects(wins,mode=='all')
                stats=np.stack([r.mean(1)for r in pairs.values()],axis=1)
                lo,hi=np.quantile(weights@stats,[.025,.975],axis=0)
                remove=removed@stats
                for j,(name,v)in enumerate(pairs.items()):
                    contrasts.append(dict(**base,contrast=name,estimate=v.mean(),lo=lo[j],hi=hi[j],delete_min=remove[:,j].min(),
                          delete_max=remove[:,j].max(),up=int((v>0).sum()),down=int((v<0).sum()),
                          **{'order'+str(i+1):int(v[:,i].sum())for i in range(3)}))
                if level=='whole':print(b,cohort,{k:int(v.sum())for k,v in wins.items()},flush=True)
    loc=OUT/mode;loc.mkdir(exist_ok=False,parents=True)
    files={k:write(loc/(k+'.csv'),v)for k,v in dict(averages=counts,effects=contrasts,counts=perorder,practice=resources).items()}
    print('verified',put(loc/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],sources=metadata,files=files,resamples=trend.K,
                 code={p.name:sha(p)for p in map(Path,[__file__,trend.__file__])})))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
