"""Does recency add anything beyond the public clock or the similarity of a demonstration?"""
import os,sys,sqlite3,csv,collections,itertools
import priority839 as rank
from priority839 import ROOT,Path,sha,put,load,np,TIMES,PHASES,ORDERS
import outage831 as old
from outage831 import base,write,bootweights
OUT=ROOT/'results/program/840'
FITS=('BE','RE','D','BW')
METRICS=old.FIELDS
FIELDS=METRICS+('assistance','search')
def fetch(source,m,k):
    folder=source.OUT/m;s=load(folder/'checked.json')
    f=folder/(k+'.csv');assert sha(f)==s['files'][k]
    with f.open()as g:yield from csv.DictReader(g)
def records(m):
    data={};meta={};pools={}
    for z in fetch(base,m,'cases'):
        if z['fit']not in FITS or z['view']not in ('D','RE'):continue
        k=(z['release'],z['key']);i=(z['fit'],z['when'],int(z['view']=='RE'))
        marks=(z['api'],int(z['incoming']),not(int(z['empty'])or int(z['seen'])),int(z['E_near_new']),int(z['E_tool1']))
        assert meta.setdefault(k,marks)==marks and i not in data.setdefault(k,{})
        assert pools.setdefault(z['api'],int(z['source']))==int(z['source'])
        data[k][i]=[float(z[f])for f in METRICS]
    assert len(meta)==len(data)==1792 and len(pools)==50 and all(len(v)==16 for v in data.values())
    ix,boot=bootweights([dict(api=k,source=v)for k,v in pools.items()])
    return data,meta,ix,boot
def references(names):
    pos={t:i for i,t in enumerate(names)}
    assert len(pos)==461
    ix=lambda a,b:pos[4,a,b]
    primary=ix('early','young')
    def cmp(x,a,b):return (x,[(a,1),(b,-1)])
    pairs=[]
    for phase in PHASES:
        for target in ('uniform','similar','distant','margin','ambiguous','either','ranked','old'):
            pairs.append(cmp(phase+'.young-'+target,ix(phase,'young'),ix(phase,target)))
    for op in ('uniform','similar','young','ranked'):
        pairs.append(cmp('early.young-random.'+op,primary,ix('random',op)))
    for op in ('young','ranked','similar'):
        pairs.append(('timing.'+op,[(ix('early',op),2),(ix('early','uniform'),-2),
                                   (ix('late',op),-2),(ix('late','uniform'),2)]))
    pairs.append(cmp('online-matched',pos[-1,'early','online'],pos[-1,'early','matched']))
    for n in (1,2,3,5,6,7,8):
        pairs.append(cmp('young.%s'%n,pos[n,'early','young'],pos[n,'early','uniform']))
    return pos,pairs
def dist(spec,meta,track):
    parts=[]
    for j in range(2,5):
        keys,names,x=rank.plans(spec[str(j)])
        assert len(keys)==(400,592,800)[j-2]
        uid=[(str(j),k)for k in keys];z=[meta[h]for h in uid]
        age=np.array([a[3]for a in z]);new=np.array([a[1]for a in z])
        assert np.array_equal(age,x[-2,0,:,0])
        assert np.array_equal(x[-2,1,:,0],np.zeros(len(uid)))
        hits=np.array([a[4]for a in z])
        assert np.all(age[hits==1]==new[hits==1])
        track.append(dict(release=j,n=len(keys),new=new.sum(),young=age.sum(),hit=(new@age),
                          accuracy=(age==new).mean(),precision=new@age/age.sum(),recall=new@age/new.sum(),
                          api=hits.mean(),wrong_age=((1-hits)*(age!=new)).mean()))
        parts.append((uid,x))
    rows=sum([k for k,_ in parts],[])
    assert len(rows)==1792 and set(rows)==set(meta)
    return names,rows,np.concatenate([a for _,a in parts],axis=2)
def masks(uid,meta,ids):
    order=np.array([int(k[0])for k in uid])
    groups=np.array([meta[k][1:3]for k in uid],int)
    indices=np.array([ids[meta[k][0]]for k in uid],int)
    for name,mask in [('all',order>0),('incoming',groups[:,0]==1),('earlier',groups[:,0]==0),('novel',groups[:,1]==1)]:
        if name=='novel':assert mask.sum()==346
        weight=np.zeros(len(uid))
        for j in (2,3,4):
            subset=mask&(order==j);n=subset.sum()
            assert n>0
            weight[subset]=1/(3*n)
            if name=='all':assert set(collections.Counter(indices[subset]).values())=={16}
        assert np.isclose(weight.sum(),1)
        yield name,int(mask.sum()),weight,indices
def evaluate(m,spec):
    tables=collections.defaultdict(list)
    d,meta,ids,boot=records(m)
    names,uid,x=dist(spec,meta,tables['lookup']);pos,pairs=references(names)
    bench={(v['fit'],v['priority'],round(16*float(v['p']))):[float(v[h])for h in METRICS]
           for v in fetch(old,m,'means') if v['group']=='all'and v['fit']in FITS
           and abs(16*float(v['p'])-round(16*float(v['p'])))<1e-10}
    assert len(bench)==len(FITS)*3*5
    lives={}
    def effect(mark,name,w):
        vals=w.sum(axis=0);ci=np.quantile(boot@w,[.025,.975],axis=0)
        for j,h in enumerate(FIELDS):
            tables['effects'].append(dict(model=m,contrast=name,**mark,metric=h,value=vals[j],lo=ci[0,j],hi=ci[1,j]))
    def total(k,outcomes,api,w):
        mat=outcomes[k].mean(axis=0)*w[:,None]
        tmp=np.zeros((50,len(FIELDS)))
        np.add.at(tmp,api,mat)
        return tmp
    for p in FITS:
        y=np.array([[[d[k][p,t,v]for v in (0,1)]for k in uid]for t in TIMES])
        assert y.shape==(2,len(uid),2,len(METRICS))
        assert np.array_equal(y[0,:,:,5],y[1,:,:,5])
        # Average the two verified counterfactual outcomes with the sealed inclusion probabilities.
        res=np.empty(x.shape[:-1]+(len(FIELDS),))
        res[...,:-2]=y[None,:,:,0,:]+x[...,:1]*(y[None,:,:,1,:]-y[None,:,:,0,:])
        res[...,-2:]=x
        for g,n,w,api in masks(uid,meta,ids):
            value=np.einsum('ktnf,n->ktf',res,w,optimize=True)
            avg=value.mean(axis=1)
            for a,(q,t,b)in enumerate(names):
                if g=='all'and q>=0:
                    assert np.isclose(avg[a,-2],q/16)and np.isclose(value[a,0,-2],rank.budgets(q,t)[0]/16)
                    if q%4==0 and b=='uniform':
                        assert np.allclose(avg[a,:-2],bench[p,t,q],atol=1e-11,rtol=1e-11)
                    if q in (0,16):assert np.allclose(avg[a,:-1],avg[pos[q,'early','uniform'],:-1])
                if g!='all'and q not in (-1,0,2,4,8,16):continue
                tables['means'].append(dict(model=m,fit=p,group=g,n=n,budget=q/16 if q>=0 else '',phase=t,priority=b,
                        before=value[a,0,0],after=value[a,1,0],**dict(zip(FIELDS,avg[a],strict=True))))
            if g=='all':
                indices={i for _,terms in pairs for i,_ in terms}|{pos[q,'early','uniform']for q in (0,8,16)}
                v={i:total(i,res,api,w)for i in indices}
                assert all(np.allclose(v[i].sum(axis=0),avg[i])for i in indices)
                lives[p]=v
                for label,terms in pairs:
                    contrast=sum(v[k]*h for k,h in terms)
                    assert abs(contrast[:,-2].sum())<1e-11
                    effect(dict(fit=p,group=g),label,contrast)
        del res
    a=lives['BE'][pos[4,'early','young']]
    for p,q,rule in [('D',0,'uniform'),('D',4,'young'),('RE',16,'uniform'),('BE',8,'uniform'),
                     ('RE',4,'young'),('BW',4,'young'),('BE',0,'uniform'),('BE',16,'uniform')]:
        effect(dict(fit='BE',group='all'),'early.young-'+p+'.'+str(q)+'.'+rule,a-lives[p][pos[q,'early',rule]])
    return tables
def main(m):
    data,stamp=rank.read()
    refs=[Path(__file__),rank.PLAN,Path(old.__file__),Path(base.__file__),old.OUT/m/'checked.json',base.OUT/m/'checked.json']
    sig={str(x.resolve().relative_to(ROOT)):sha(x)for x in refs}
    tables=evaluate(m,data)
    out=OUT/m;out.mkdir(exist_ok=False,parents=True)
    print(m,'verified',put(out/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],sig=sig,decisions=stamp,
          files={k:write(out/(k+'.csv'),v)for k,v in tables.items()})))
if __name__=='__main__':
    os.umask(0o077)
    for m in sys.argv[1:]:main(m)

