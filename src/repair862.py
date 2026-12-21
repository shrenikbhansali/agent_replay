"""A trial of display selection without a reference at deployment. Join only certified choices to existing runs."""
import sqlite3,os,sys,collections,itertools,csv
import remind861 as gate
from remind861 import ROOT,Path,stream,rank,load,put,hx,sha,train,FITS
import recount766 as repeat
from recount766 import write,read
import numpy as np
OUT=ROOT/'results/program/862'
M=('joint','method','arguments','valid','inputs','outputs')
R=('route','reverse','other','plus','minus','half','Broute','Bplus','Bminus','Bhalf')
WINNERS={'best':('plus','minus'),'Bbest':('Bplus','Bminus'),
      'replace.best':('replace.plus','replace.minus'),'replace.Bbest':('replace.Bplus','replace.Bminus')}
def data(m,d,keys):
    a=repeat.prior.OUT/m/(d+'_AO')
    b=repeat.OUT/m/d
    cert=load(a/'checked.json');recovered=load(b/'checked.json')
    assert recovered['source']==sha(a/'checked.json')and recovered['model']==m and recovered['draws']==d
    for p,c in [(a,cert),(b,recovered)]:
        assert all(sha(p/(k+'.csv'))==v for k,v in c['files'].items())
    index={u:i for i,u in enumerate(keys)}
    assignments={v:train.assignments(v)for v in FITS}
    info={};pair={}
    raw={k:np.full((len(keys),len(d),7,2,len(M)),np.nan)for k in 'AO'}
    with (a/'cases.csv').open() as f:
        for r in csv.DictReader(f):
            assert r['m']==m
            j=index[r['key']];api=r['api'];v=r['arm'];bit=int(r['sign'])
            assert info.setdefault(r['key'],(api,int(r['novel'])))==(api,int(r['novel']))
            assert pair.setdefault(api,(int(r['at']),int(r['pair'])))==(int(r['at']),int(r['pair']))
            assert bit==assignments.get(v,{}).get(api,{}).get('sign',0)
            assert r['focus']in ('1','-1')and int(r['seed'])==stream.SEEDS[r['draw']]
            dest=raw[r['kind']][j,d.index(r['draw']),stream.CELLS.index(v),int(r['focus']=='1')]
            assert np.isnan(dest).all()
            dest[:]=[int(r[k])for k in M]
            assert dest[0]==dest[1]*dest[2] and dest[2]<=dest[3]
    assert set(info)==set(keys)and len(pair)==50
    assert stream.CELLS==FITS+('B',)and all(np.isfinite(x).all()for x in raw.values())
    assert np.all(raw['O'][:,:,:,0,4]==raw['O'][:,:,:,1,4])
    assert np.all(raw['A'][:,:,:,1,4]==raw['O'][:,:,:,1,4])
    return info,pair,raw,read(b/'means.csv'),sha(b/'checked.json')
def matrix(apis,paired,keys,truth,rep=10000):
    n=len(apis);index={a:i for i,a in enumerate(apis)}
    avg=np.zeros((n,len(keys)))
    for j,k in enumerate(keys):
        if k in truth:avg[index[truth[k]],j]=1
    assert np.all(avg.sum(1)>0)and avg.sum()==len(truth)
    avg/=avg.sum(axis=1,keepdims=True)
    mass=np.zeros((rep+1,n));mass[0]=1
    rng=np.random.default_rng(11861)
    for c in range(4):
        pools=collections.defaultdict(list)
        for a in apis:
            at,p=paired[a]
            if at!=c:continue
            if c==3:pools[a].append(a)
            elif p<0:mass[1:,index[a]]=1
            else:pools[p].append(a)
        if not pools:continue
        size=len(pools);counts=rng.multinomial(size,[1/size]*size,size=rep)
        for i,k in enumerate(sorted(pools)):
            for a in pools[k]:mass[1:,index[a]]=counts[:,i]
    assert (mass.sum(1)>0).all()
    mass/=mass.sum(axis=1,keepdims=True)
    assert np.allclose(avg.sum(1),1)and np.allclose(mass.sum(1),1)
    return avg,mass
def choose(arr,sign,extra):
    # Dimensions of a history are [query, initialization, assignment, order, metric].
    minus,plus=arr[:,:,:6,0],arr[:,:,:6,1]
    bm=np.broadcast_to(arr[:,:,6:7,0],minus.shape)
    bp=np.broadcast_to(arr[:,:,6:7,1],plus.shape)
    def take(x,p,q):return np.where(x[:,None,:,None]>0,p,q)
    vals=[take(sign,plus,minus),take(-sign,plus,minus),take(extra,plus,minus),plus,minus,
          (minus+plus)/2,take(sign,bp,bm),bp,bm,(bp+bm)/2]
    assert len(vals)==len(R)and np.all(vals[0]+vals[1]==plus+minus)
    return dict(zip(R,vals,strict=True))
def score(m):
    d='123'if m=='olmo7'else'1'
    table,decisions=gate.access()
    keys=sorted(table)
    info,pair,raw,rebuild,receipt=data(m,d,keys)
    refs={z['key']:z for z in rank.extra.fetch('reference')}
    archive,_=rank.queries()
    assert set(keys)==set(refs)and all(hx(refs[k]['action'])==info[k][0]for k in keys)
    assn={v:train.assignments(v)for v in FITS}
    true=np.asarray([[assn[v].get(info[k][0],{}).get('sign',0)for v in FITS]for k in keys])
    results=collections.defaultdict(list)
    for h in 'EW':
        sign=np.array([[table[k][h]['choice'][v]for v in FITS]for k in keys])
        nextsign=sign[:,[FITS.index(gate.nextmap(v))for v in FITS]]
        near=[archive[table[k][h]['source']]for k in keys]
        correct=np.asarray([int(x['action']==refs[k]['action'])for k,x in zip(keys,near,strict=True)])
        match=np.asarray([int(stream.old.call(x)==stream.old.call(refs[k]))for k,x in zip(keys,near,strict=True)])
        assert np.all(match<=correct)and np.all((true[correct>0]==sign[correct>0])|(true[correct>0]==0))
        for part in ('all','paired','novel'):
            selected={k:a for k,(a,n)in info.items()if part=='all'or (pair[a][1]>=0 and (part=='paired'or n))}
            apis=sorted(set(selected.values()))
            assert (len(apis),len(selected))=={'all':(50,1169),'paired':(36,833),'novel':(24,176)}[part]
            avg,w=matrix(apis,pair,keys,selected)
            base=dict(model=m,part=part,n=len(selected),apis=len(apis),search=h)
            def add(group,fields,sim):
                assert len(sim)==10001
                lo,hi=np.quantile(sim[1:],[.025,.975])
                results[group].append(dict(**base,**fields,value=sim[0],lo=lo,hi=hi))
            for what,v in [('method',correct),('call',match),('covered',(true!=0).mean(1)),
                         ('right_display',(true==sign).mean(1)),('plus',(sign>0).mean(1))]:
                add('routing',dict(metric=what),w@(avg@v))
            for kind in 'OA':
                chosen=choose(raw[kind],sign,nextsign);sims={}
                if part!='all':
                    orig,=[x for x in rebuild if x['view']==kind and x['part']==('all'if part=='paired'else 'novel')]
                    # For the reconstruction only, give the 14 unassigned tools the ascending default.
                    # They carry zero weight in both reconstructed contrasts.
                    assert all(pair[a][1]>=0 for a in selected.values())
                    oracle=choose(raw[kind],np.where(true==0,1,true),nextsign)['route']
                    def mean(z):return (avg@z[...,0].mean(axis=(1,2))).mean()
                    assert abs(mean(oracle)-float(orig['aligned']))<1e-10
                    assert abs(mean(chosen['Bhalf'])-float(orig['uniform']))<1e-10
                    assert (avg@((sign==true).mean(1)-correct)).min()>=-1e-10
                for name,r in chosen.items():
                    assert r.shape==(len(keys),len(d),6,len(M))
                    summary=avg@r.mean(axis=(1,2))
                    for j,metric in enumerate(M):
                        if metric=='joint':continue
                        add('details',dict(kind=kind,rule=name,metric=metric),w@summary[:,j])
                    for which,values in [(name,r[...,0]),('replace.'+name,r[...,2]*correct[:,None,None])]:
                        unit=avg@values.reshape(len(keys),-1)
                        sims[which]=w@unit
                for name,(u,v) in WINNERS.items():sims[name]=np.maximum(sims[u],sims[v])
                sims['copy']=np.broadcast_to((w@(avg@match))[:,None],sims['route'].shape)
                assert np.allclose(sims['route']+sims['reverse'],2*sims['half'])
                for rule,sim in sims.items():
                    add('means',dict(kind=kind,rule=rule),sim.mean(axis=1))
                    for i,(seed,fit)in enumerate(itertools.product(d,FITS)):
                        results['fits'].append(dict(**base,kind=kind,draw=seed,assignment=fit,rule=rule,value=sim[0,i]))
                    if rule!='route':add('effects',dict(kind=kind,contrast='route-'+rule),
                            (sims['route']-sim).mean(axis=1))
                del sims,chosen
            print('verified',m,part,h,flush=True)
    dst=OUT/m;dst.mkdir(exist_ok=False,parents=True)
    files={k:write(dst/(k+'.csv'),q)for k,q in results.items()}
    print('sealed',m,put(dst/'checked.json',dict(files=files,code=sha(Path(__file__)),job=os.environ['SLURM_JOB_ID'],
        decisions=decisions,source=receipt)),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    for m in sys.argv[1:]:score(m)
