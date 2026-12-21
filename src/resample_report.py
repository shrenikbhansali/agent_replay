"""317. Matched, clustered effects of receiving verification histories collected under two different deployments."""
from factor307 import read,write,D,stats,runfile
from pathlib import Path
import numpy as np,itertools,sys,json,hashlib
ROOT=D.parents[2]
def get(c,a,i,t,j):
    tag=f'branch317_{c}_{a}_{i}_{t}_{j}_b'
    def tab(key):return read(D/f'{tag}_{key}.csv')
    observations=tab('cases')
    z={k:[r for r in observations if r['key']==k]for k in ('UP','UL')}
    def index(d):return [(r['uid'],r['toolset'])for r in d]
    ref=index(z['UP'])
    assert ref==index(z['UL']) and len(set(ref))==len(ref)=={'m':433,'h':711}[a]
    cols=['joint','nodes','path','first','solved']
    y={(k,p):np.array([float(r[p])for r in v])for k,v in z.items()for p in cols}
    for p in cols:y['difference',p]=y['UP',p]-y['UL',p]
    cost=tab('cost')
    small=tab('size')
    assert len(cost)==2 and cost[0]['same']==cost[1]['same']
    assert len(small)==8 and sum(int(r['same'])for r in small)==int(cost[0]['same'])
    assert sum(int(r['draws'])for r in small)==1536
    for row in small:assert abs(float(row['expected'])-int(row['common'])/max(int(row['UP']),int(row['UL'])))<1.e-10
    d,=[q for q in (ROOT/'runs').glob(tag+'_*')if(q/'done.json').exists()]
    state=json.loads((d/'done.json').read_text())
    hist=(d/'histories.json').read_bytes()
    assert hashlib.sha256(hist).hexdigest()==state['sig']
    m=json.loads(hist)
    for k in ['UP','UL']:
        assert m['hashes'][k][0]==runfile(c,a,k,i)
        assert state['fork']==state['reports'][k]['start_hash']
    return ref,y,cost,hashlib.sha256(hist).hexdigest()
def aggregate(a,cols,seeds,cross=True):
    ref=None;rows=[];cost=[];stats0=[];guide={}
    for i,j in itertools.product(cols,seeds):
        z={}
        for c,t in (['11','17','71','77']if cross else ['11','77']):
            keys,y,m,fp=get(c,a,i,t,j)
            if ref is None:ref=keys
            assert ref==keys
            assert guide.setdefault((i,j,c),fp)==fp
            cost.extend(m)
            k=c+t
            for (kind,metric),values in y.items():
                z[metric,k+'_'+kind]=values
                rows.append(dict(collector=c,recipient=t,stream=i,recipient_seed=j,metric=metric,arm=kind,
                     mean=values.mean(),same=m[0]['same'],draws=m[0]['draws']))
        if cross:
            for p in ['joint','nodes','path','first','solved']:
                v11,v17,v71,v77=[z[p,r+'_difference']for r in ['11','17','71','77']]
                z[p,'collector']=(v77+v71-v11-v17)/2.
                z[p,'recipient']=(v77+v17-v11-v71)/2.
                z[p,'interaction']=v77-v71-v17+v11
                z[p,'mean']=(v11+v17+v71+v77)/4.
        if stats0:assert list(stats0[0])==list(z)
        stats0.append(z)
    gr=[v for k,v in ref]
    src=np.stack([list(v.values())for v in stats0],axis=1)
    out=stats(list(stats0[0]),src,gr,317,8000)
    split=src.reshape(len(out),len(cols),len(seeds),len(ref)).mean(3)
    for row,g in zip(out,split):
        row.pop('both_low');row.pop('both_high')
        row.update(min_collector=g.mean(1).min(),max_collector=g.mean(1).max(),
              min_recipient=g.mean(0).min(),max_recipient=g.mean(0).max())
    tag=f'replay317_{a}_'+('_'.join(map(str,cols)))+'_r'+('_'.join(map(str,seeds)))+('_full'if cross else '_same')
    for k,d in [('summary',out),('charges',cost),('runs',rows)]:write(D/f'{tag}_{k}.csv',d)
    for t in out:
        if t['metric']=='joint'and (t['contrast'].endswith('_difference')or '_'not in t['contrast']):
            print(tag,t['contrast'],*[round(float(t[v])*100,3)for v in ('avg','low','high','min_seed','max_seed','min_collector','max_collector','min_recipient','max_recipient')],flush=True)
    print('verified',tag,len(out),len(cost),len(rows),flush=True)
if __name__=='__main__':
    for a in sys.argv[1]:aggregate(a,list(map(int,sys.argv[2].split(','))),list(map(int,sys.argv[3].split(','))),sys.argv[4]=='full')
