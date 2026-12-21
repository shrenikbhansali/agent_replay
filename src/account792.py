"""Decompose an exact-count difference, with paired checks of the previous estimators."""
import sqlite3,sys,os,itertools,collections,math,csv,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'results/program'
PLAN=ROOT/'notes/792_plan.md'
OUT=SRC/'792'
METRICS=('exact','invalid','wrong','arguments','valid_mass','valid_part','other_part','method')
SIZES=[12,13,12,13]
DRAWS=10000
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,which):
    sig=json.loads((p/'checked.json').read_text())
    f=p/(which+'.csv')
    assert digest(f)==sig['files'][which],(f,digest(f),sig['files'][which])
    with f.open()as g:yield from csv.DictReader(g)
def lookup(path,**choice):
    row,=[r for r in read(path,'effects')if all(r[k]==v for k,v in choice.items())]
    return row
def error(row,name=''):
    j,v,m=map(int,(row[name+x]for x in ('joint','valid','method')))
    assert 0<=j<=m<=1 and j<=v<=1
    return j,1-v,v*(1-m),v*m-j,m
def difference(a,b,c,d,scale=1.):
    x=np.asarray([a,b,c,d])
    assert np.all(x[:,:4].sum(1)==1)
    j,i,w,t,m=(x[0]-x[1]-x[2]+x[3])*scale
    clean=int(not x[:,1].any())
    return np.array([j,-i,-w,-t,clean,j*clean,j*(1-clean),m])
def test():
    q=[error(dict(joint=j,method=m,valid=v))for j,m,v in ((0,0,0),(0,1,0),(0,0,1),(0,1,1),(1,1,1))]
    assert difference(q[4],q[0],q[3],q[4]).tolist()==[2,1,0,1,0,0,2,1]
    assert difference(q[3],q[2],q[4],q[3],.5).tolist()==[-.5,0,.5,-1,1,-.5,0,.5]
def check(rows,study,kind,part,n,draws,ref):
    assert draws.shape==(1+DRAWS,len(METRICS))
    assert np.allclose(draws[:,0],draws[:,1:4].sum(1),atol=2e-12,rtol=0,equal_nan=True)
    assert np.allclose(draws[:,0],draws[:,5:7].sum(1),atol=2e-12,rtol=0,equal_nan=True)
    assert int(ref['n'])==n
    valid=np.isfinite(draws[1:,0])
    assert int(valid.sum())==int(ref.get('valid_draws',DRAWS))
    limits=np.quantile(draws[1:][valid],[.025,.975],axis=0)
    vec=draws[0]
    assert np.allclose(vec[0],float(ref.get('value')or ref['estimate']),atol=1e-12,rtol=0),(vec[0],ref)
    if ref['lo']:
        assert np.allclose(limits[:,0],[float(ref['lo']),float(ref['hi'])],atol=1e-11,rtol=0),(limits[:,0],ref)
    print(study,kind,part,n,*[round(v*100,3)for v in vec],flush=True)
    for k,t in enumerate(METRICS):
        lo,hi=limits[:,k]if ref['lo']else('','')
        rows.append(dict(study=study,contrast=kind,part=part,n=n,metric=t,value=vec[k],lo=lo,hi=hi,valid=int(valid.sum())))
def menus(path,out):
    buckets=collections.defaultdict(dict);ids={};draws=set()
    for row in read(path,'cases'):
        if row['sign']=='0':continue
        op=row['api'];sv=int(row['at']),int(row['pair'])
        assert ids.setdefault(op,sv)==sv and sv[1]>=0
        k=row['kind'],op,row['key'],row['draw'],row['arm'][1:]
        draws.add(row['draw'])
        target=int(row['sign']),int(row['focus'])
        assert target not in buckets[k]
        buckets[k][target]=error(row)
    keys=sorted(set(ids.values()))
    assert len(ids)==36 and len(keys)==18
    pool=collections.defaultdict(list)
    for (kind,op,q,d,v),b in buckets.items():
        assert len(b)==4
        pool[kind,op,q].append(difference(b[1,1],b[1,-1],b[-1,1],b[-1,-1],.5))
    by=collections.defaultdict(list)
    for (kind,op,q),r in pool.items():
        assert len(r)==len(draws)*3
        by[kind,op].append(np.mean(r,0))
    W=np.ones((1+DRAWS,18))/18
    rng=np.random.default_rng(17748)
    for g in range(3):
        sub=[i for i,key in enumerate(keys)if key[0]==g];assert len(sub)==6
        W[1:,sub]=rng.multinomial(6,np.full(6,1/6),size=DRAWS)/18
    for kind in 'AO':
        series=[];n=0
        for group in keys:
            ops=[op for op in ids if ids[op]==group];assert len(ops)==2
            n+=sum(len(by[kind,op])for op in ops)
            series.append(np.mean([np.mean(by[kind,op],0)for op in ops],0))
        ref=lookup(path,group='paired',part='all',kind=kind,contrast='D',metric='joint',draw='mean',assignment='mean')
        check(out,'748',kind,'paired',n,W@np.asarray(series),ref)
def practice(path,out,study):
    bucket=collections.defaultdict(dict);meta={}
    for r in read(path,'cases'):
        k=r['api'],r['release'],r['key']
        assert meta.setdefault(r['api'],int(r['source']))==int(r['source'])
        assert r['arm']not in bucket[k]
        bucket[k][r['arm']]=(error(r,'R_'),error(r,'D_'))
    ops=sorted(meta);assert len(ops)==50
    W=np.ones((1+DRAWS,50))
    rng=np.random.default_rng(11759)
    for j,n in enumerate(SIZES,1):
        loc=[i for i,op in enumerate(ops)if meta[op]==j]
        assert len(loc)==n
        W[1:,loc]=rng.multinomial(n,[1/n]*n,DRAWS)
    for v,w in (('R','J'),('R','K'))if study=='761'else (('A','M'),('V','U')):
        for g in ('earlier','incoming'):
            pool=collections.defaultdict(list);count=0
            for (op,i,k),b in bucket.items():
                if (g=='incoming')!=(meta[op]==int(i)):continue
                pool[i,op].append(difference(*b[v],*b[w]));count+=1
            mass=collections.Counter(i for i,_ in pool.keys());assert len(mass)==3
            series=np.zeros((50,len(METRICS)))
            for (i,op),points in pool.items():series[ops.index(op)]+=np.mean(points,0)/(len(mass)*mass[i])
            name=v+'-'+w
            ref=lookup(path,group=g,contrast=name,metric='V')
            check(out,study,name,g,count,W@series,ref)
def dialogue(path,out):
    from outcomes765 import weights
    bucket=collections.defaultdict(dict);users=collections.defaultdict(set);flags={}
    for row in read(path,'cases'):
        k=row['order'],row['release'],row['service'],row['dialogue'],row['decision']
        users[k[2]].add(k[3])
        what=('incoming'if int(row['incoming'])else'earlier',int(row['new_payload']))
        assert flags.setdefault(k,what)==what
        index=row['policy'],row['phase'],row['view']
        assert index not in bucket[k]
        bucket[k][index]=error(row)
    assert len(users)==8 and all(len(u)==32 for u in users.values())
    for name in ('B.withdraw','L-P.post'):
        for age,part in itertools.product(('incoming','earlier'),('all','novel')):
            pool=collections.defaultdict(lambda:collections.defaultdict(list));count=0
            for k,b in bucket.items():
                if flags[k][0]!=age or (part=='novel'and not flags[k][1]):continue
                assert len(b)==16
                def pair(v,t):return b[v,t,'L'],b[v,t,'F']
                delta=difference(*pair('B','before'),*pair('B','after'))if name=='B.withdraw'else difference(*pair('L','after'),*pair('P','after'))
                pool[k[:3]][k[3]].append(delta);count+=1
            orders=collections.defaultdict(lambda:collections.defaultdict(list))
            for (o,i,s),cases in pool.items():
                keys=tuple(sorted(users[s]))
                keep=weights(s,keys)[:,[q in cases for q in keys]]
                total=keep.sum(1,keepdims=True)
                w=keep/np.where(total>0,total,np.nan)
                means=np.asarray([np.mean(cases[q],axis=0)for q in keys if q in cases])
                orders[o][i].append(w@means)
            panel=np.mean([np.mean([np.mean(x,0)for x in steps.values()],0)for steps in orders.values()],0)
            ref=lookup(path,order='pool',part=part,panel=age,contrast=name)
            check(out,'765',name,age+'_'+part,count,panel,ref)
def main(model,study,fold):
    test()
    path=SRC/study/model/fold
    output=[]
    if study=='748':menus(path,output)
    elif study in ('761','775'):practice(path,output,study)
    elif study=='765':dialogue(path,output)
    else:raise ValueError(study)
    dest=OUT/model/study/fold
    dest.mkdir(parents=True,exist_ok=False)
    f=dest/'effects.csv'
    with f.open('x')as buff:
        w=csv.DictWriter(buff,fieldnames=list(output[0]))
        w.writeheader();w.writerows(output)
    record=dict(model=model,study=study,fold=fold,job=os.environ['SLURM_JOB_ID'],plan=digest(PLAN),script=digest(Path(__file__)),
                source=digest(path/'checked.json'),effects=digest(f))
    (dest/'checked.json').write_text(json.dumps(record,sort_keys=True)+'\n')
if __name__=='__main__':
    os.umask(0o077)
    for cmd in sys.argv[1:]:main(*cmd.split(','))

