"""A four-display accounting of coverage and consistency from certified 884 scores only."""
import sqlite3,os,sys,csv,collections,itertools,gzip,math
import numpy as np
import fit884 as prior
from fit884 import ROOT,Path,load,sha,put,FITS,RULES,VIEWS,METHODS,write
OUT=ROOT/'results/program/902'
assert VIEWS==tuple("DFRL")
MATRIX=np.array(list(itertools.product(range(2),repeat=4)),int)
BITS=2**np.arange(3,-1,-1)
assert np.array_equal(MATRIX@BITS,np.arange(16))
COUNT=MATRIX.sum(1)
def probability():
    p=np.array([[1-math.comb(4-n,k)/math.comb(4,k)for k in range(1,5)]for n in range(5)])
    for k in range(1,5):
        y=np.mean([MATRIX[:,z].any(1)for z in itertools.combinations(range(4),k)],0)
        np.testing.assert_allclose(y,p[COUNT,k-1])
    assert np.array_equal(p[:,0],np.arange(5)/4)
    return p
P=probability()
def movement(a,b):
    # a and b are indices into a 16-state display table. All measures are
    # original-traffic contributions (a negative sign is part of a loss).
    x,y=COUNT[a]/4,COUNT[b]/4
    da,db=MATRIX[a,0],MATRIX[b,0]
    d=dict(delta=y-x,gain=y*(x==0),loss=-x*(y==0),within=(y-x)*((x>0)&(y>0)),
        reach=(y>0)*1.-(x>0),added=(x==0)&(y>0),dropped=(x>0)&(y==0),
        uniform=(y==1)*1.-(x==1),stable_gain=(x<1)&(y==1),stable_loss=(x==1)&(y<1),
        direct=db-da,direct_gain=db*(x==0),direct_loss=-da*(y==0),direct_within=(db-da)*((x>0)&(y>0)),
        changed=a!=b,swap=(a!=b)&(x==y),
        acquired=((MATRIX[b]>MATRIX[a]).mean(-1)),eroded=((MATRIX[b]<MATRIX[a]).mean(-1)))
    d.update({'try'+str(k):P[COUNT[b],k-1]-P[COUNT[a],k-1]for k in range(1,5)})
    for l,r in [('delta',d['gain']+d['loss']+d['within']),('delta',d['acquired']-d['eroded']),
                ('direct',d['direct_gain']+d['direct_loss']+d['direct_within']),
                ('reach',d['added']*1.-d['dropped']),('uniform',d['stable_gain']*1.-d['stable_loss']),
                ('reach',d['try4']),('delta',d['try1'])]:
        np.testing.assert_allclose(d[l],r,atol=1e-14)
    return d
def levels(a):
    x=COUNT[a]/4
    return dict(mean=x,reach=x>0,uniform=x==1,direct=MATRIX[a,0],single=COUNT[a]==1,
                partial=(x>0)&(x<1),**{'try'+str(k):P[COUNT[a],k-1]for k in range(1,5)})
def collect(m):
    src=prior.OUT/m;f=src/'checked.json';s=load(f)
    assert s['m']==m and len(s['refs'])==51 and s['assessor']==sha(Path(prior.__file__))
    for name,sig in s['files'].items():
        assert sha(src/('val.npz'if name=='values'else name+'.csv'))==sig
    def table(name):
        with (src/(name+'.csv')).open()as h:return list(csv.DictReader(h))
    tab=table('meta')
    assert len(tab)==460==len(set(r['key']for r in tab))
    for r in tab:
        for k in set(r)-{'key','api'}:r[k]=int(r[k])
        assert r['fresh']==int(r['novel']and not(r['practice1']or r['practice2']))
    baseline={(r['panel'],r['block'],r['rule'],r['endpoint']):float(r['value'])for r in table('levels')
              if r['mode']=='serving'and r['metric']=='joint'and r['endpoint']in ('D','mean')}
    with np.load(src/'val.npz',allow_pickle=False)as z:
        order=list(map(tuple,z['labels'].tolist()))
        assert tuple(z['metrics'])==prior.METRICS and tuple(z['views'])==VIEWS
        val=z['values'][...,0]
    assert val.shape==(460,95,4)and np.isin(val,[0,1]).all()
    assert len(set(order))==95
    return tab,{h:val[:,i]@BITS for i,h in enumerate(order)},baseline,sha(f)
def distribution(a,b,weights):
    # Return exact raw counts and cluster-weighted probabilities for each cell.
    y=(16*a+b).ravel()
    n=np.bincount(y,minlength=256).reshape(16,16)
    w=np.bincount(y,weights=weights.ravel(),minlength=256).reshape(16,16)
    u=(5*COUNT[a]+COUNT[b]).ravel()
    c=np.bincount(u,minlength=25).reshape(5,5)
    v=np.bincount(u,weights=weights.ravel(),minlength=25).reshape(5,5)
    assert n.sum()==c.sum()==a.size and abs(w.sum()-1)<1e-10 and abs(v.sum()-1)<1e-10
    proj=np.eye(5)[COUNT]
    for f,g in [(n,c),(w,v)]:np.testing.assert_allclose(proj.T@f@proj,g,atol=1e-12)
    return n,w,c,v
def report(m,meta,patterns,baseline):
    db=collections.defaultdict(list)
    blocks=dict(pool=FITS[:6],B=FITS[-1:],rep1=FITS[:2],rep2=FITS[2:4],rep3=FITS[4:6])
    for panel in ('all','novel','fresh'):
        ix=[i for i,r in enumerate(meta)if panel=='all'or r[panel]]
        if not ix:continue
        sub=[meta[i]for i in ix];cnt=collections.Counter(x['api']for x in sub)
        w=np.array([1/(len(cnt)*cnt[x['api']])for x in sub])[:,None]
        keys=sorted(set(prior.identifiers(sub,False)))
        draws=prior.sampling(keys)
        for block,us in blocks.items():
            desc=dict(model=m,panel=panel,block=block,apis=len(cnt),n=len(ix),fits=len(us))
            weights=w*np.ones((1,len(us)))/len(us)
            rules=RULES+(['N1','N2']if block=='rep1'else[])
            table={v:np.stack([patterns[u,v][ix]for u in us],-1)for v in rules}
            pairs=[(t,'0')for t in rules if t!='0']
            for g in '12':
                pairs.append(('T'+g,'I'+g))
                pairs.extend((t+g,'U'+g)for t in METHODS if t!='U')
                if block=='rep1':pairs.append(('N'+g,'T'+g))
            pairs.extend((r+'2',r+'1')for r in METHODS)
            def measure(h,b,d):
                fields=list(d);arr=np.stack(list(d.values()),axis=-1).mean(1)
                labels,matrix,wt=prior.average(sub,arr,False)
                assert keys==labels
                mu=wt@matrix
                np.testing.assert_allclose(mu,w[:,0]@arr,atol=1e-12)
                ci=block in ('pool','B')
                lo,hi=np.quantile(draws@matrix,[.025,.975],axis=0)if ci else (['']*len(fields),)*2
                for i,field in enumerate(fields):
                    db['levels'if not b else'effects'].append(dict(**desc,rule=h,baseline=b,metric=field,
                       value=mu[i],lo=lo[i],hi=hi[i]))
                return dict(zip(fields,mu,strict=True))
            ref={}
            for h,t in table.items():
                ref[h]=measure(h,'',levels(t))
                for endpoint,field in [('D','direct'),('mean','mean')]:
                    key=(panel,block,h,endpoint)
                    if key in baseline:assert abs(ref[h][field]-baseline[key])<1e-10
                    elif m!='sim'and not h.startswith('N'):assert panel!='all'and block.startswith('rep')
            for h,b in pairs:
                t,z=table[b],table[h]
                d=measure(h,b,movement(t,z))
                for k in ('reach','uniform','direct','mean','try1','try2','try3','try4'):
                    assert abs(d[k if k!='mean'else'delta']-(ref[h][k]-ref[b][k]))<1e-10
                n,w16,c,w5=distribution(t,z,weights)
                for name,raw,rate in [('patterns',n,w16),('counts',c,w5)]:
                    for j,k in np.ndindex(raw.shape):
                        db[name].append(dict(**desc,rule=h,baseline=b,before=format(j,'04b')if name=='patterns'else j,
                           after=format(k,'04b')if name=='patterns'else k,count=int(raw[j,k]),rate=rate[j,k]))
        print('accounted',m,panel,len(ix),len(cnt),flush=True)
    return db
def planted():
    a=np.array([0,15,8,4,12,10,1,14]);b=np.array([15,0,2,15,3,5,0,8])
    d=movement(a,b)
    assert np.array_equal(d['gain'],[1,0,0,0,0,0,0,0])
    assert np.array_equal(d['loss'],[0,-1,0,0,0,0,-.25,0])
    assert np.array_equal(d['within'],[0,0,0,.75,0,0,0,-.5])
    assert np.array_equal(d['swap'],[0,0,1,0,1,1,0,0])
    assert d['direct_gain'][0]==1 and d['direct_within'][2]==-1 and d['uniform'][3]==1
    assert abs(P[2,1]-5/6)<1e-10 and P[1,2]==.75
    i,j=np.indices((16,16))
    movement(i,j)
    n,w,c,v=distribution(i,j,np.ones_like(i)/256)
    assert np.array_equal(n,np.ones_like(n)) and c[2,2]==36
    tab=[dict(api=str(i//2),at=i//4,novel=i!=3,fresh=i<3)for i in range(8)]
    order=[(u,h)for u in FITS for h in RULES]+[(u,'N'+s)for u in FITS[:2]for s in '12']
    pats={(u,h):(b if h.startswith('T')else a)for u,h in order}
    db=report('sim',tab,pats,{('all','pool','T1','mean'):float(COUNT[b].mean()/4)})
    def get(tbl,**kw):
        rows=[r for r in db[tbl]if r['panel']=='all'and r['block']=='pool'and all(r[k]==x for k,x in kw.items())]
        assert len(rows)==1
        return rows[0]
    assert get('effects',rule='T1',baseline='0',metric='gain')['value']==1/8
    assert get('patterns',rule='T1',baseline='I1',before='0000',after='1111')['count']==6
    assert get('counts',rule='T1',baseline='I1',before=2,after=2)['count']==12
    assert get('effects',rule='T2',baseline='T1',metric='delta')['lo']==0
    print('verified planted',sha(Path(__file__)))
def run(m):
    meta,patt,baseline,src=collect(m)
    db=report(m,meta,patt,baseline);out=OUT/m;out.mkdir(parents=True,exist_ok=False)
    files={k:write(out/(k+'.csv'),v)for k,v in db.items()}
    print('verified',put(out/'checked.json',dict(model=m,ref=src,files=files,job=os.environ['SLURM_JOB_ID'],
          code=sha(Path(__file__)),probability=P.tolist())))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['planted']:planted()
    else:run(*sys.argv[1:])
