"""Shared conditional contrasts across fixed fitted systems and repeated requests."""
import sqlite3,os,sys,functools,collections,itertools,csv
import responses720 as original
from responses720 import Path,ROOT,sha,put,load,hx,np,write
OUT=ROOT/'results/program/724'
class Design:
    """Keep full fixed-order pairing. Rows are indexed by (order, request key)."""
    def __init__(self,ds,orders):
        self.ds=ds;self.orders=orders
        self.data={}
        for o in orders:
            _,meta,_=original.prep(ds,o)
            self.data.update({(o,k):dict(order=o,key=k,**z)for k,z in meta.items()})
        self.tags=sorted(self.data)
        assert len(self.tags)==(800 if ds=='ste'else 520)*len(orders)
        self.clusters=original.distribution(ds,list(self.data.values()))
        self.final=3 if ds=='ste'else 7
    def weights(self,which='all'):
        select=[];by=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(list)))
        for i,t in enumerate(self.tags):
            x=self.data[t]
            if which=='earlier' and x['at']==self.final:continue
            if which=='latest' and x['at']<self.final:continue
            s=x['service']
            by[t[0]][s][s if self.ds=='ste'else x['unit']].append(i)
            select.append(i)
        assert set(by)==set(self.orders)
        groups=sorted({k for row in by.values()for per in row.values()for k in per})
        blocks=np.zeros((len(by),len(groups),len(self.tags)),float)
        ci={k:i for i,k in enumerate(groups)}
        for j,o in enumerate(self.orders):
            row=by[o]
            for serv,per in row.items():
                for u,idx in per.items():
                    blocks[j,ci[u],idx]=1./len(row)/len(per)/len(idx)
        assert np.allclose(blocks.sum(axis=(1,2)),1)
        assert np.all((blocks.sum(axis=(0,1))>0)==np.isin(np.arange(len(self.tags)),select))
        return blocks,groups,select
    def analyze(self,matrix,contrasts,which='all'):
        names=list(matrix)
        assert len(names)==len(set(names))
        y=np.stack([matrix[c]for c in names],axis=1).astype(float)
        assert y.shape==(len(self.tags),len(names))and np.isfinite(y).all()
        blocks,groups,sel=self.weights(which)
        w=blocks.mean(0)
        byorder=blocks.sum(1)@y
        point=byorder.mean(0)
        draws=np.stack([self.clusters[k]for k in groups],axis=1)
        assert np.allclose((draws@w.sum(1)),1)
        rep=draws@(w@y)
        assert np.allclose((w@y).sum(0),point)
        info=dict(ds=self.ds,panel=which,n=len(sel),requests=len({self.tags[i][1]for i in sel}),clusters=len(groups))
        means=[];effects=[]
        def orders(x):return {'order'+o:r for o,r in zip(self.orders,x,strict=True)}
        bounds=np.quantile(rep,[.025,.975],axis=0)
        for j,name in enumerate(names):
            means.append(dict(**info,system=name,estimate=point[j],lo=bounds[0,j],hi=bounds[1,j],**orders(byorder[:,j])))
        for label,terms in contrasts.items():
            idx=[(names.index(key),weight)for key,weight in terms]
            delta=sum(point[j]*s for j,s in idx)
            vals=sum(rep[:,j]*s for j,s in idx)
            ci=np.quantile(vals,[.025,.975])
            given=sum(byorder[:,j]*s for j,s in idx)
            repair=damage=base=rr=dr=rc=dc=''
            if len(idx)==2 and idx[0][1]==1 and idx[1][1]==-1:
                a=y[:,idx[0][0]];b=y[:,idx[1][0]]
                if np.isin(a,[0,1]).all()and np.isin(b,[0,1]).all():
                    k=w.sum(0)
                    a1=a*(1-b);a0=(1-a)*b
                    repair=k@a1;damage=k@a0;base=k@b
                    rc=int(a1[sel].sum());dc=int(a0[sel].sum())
                    if base<1-1e-10:rr=repair/(1-base)
                    if base>1e-10:dr=damage/base
                    assert abs(repair-damage-delta)<1e-9
            effects.append(dict(**info,comparison=label,delta=delta,lo=ci[0],hi=ci[1],base=base,gain=repair,loss=damage,
               repairs=rc,damages=dc,conditional_repair=rr,conditional_damage=dr,**orders(given)))
        return means,effects
def diff(a,b):return [(a,1),(b,-1)]
def interaction(a,b,c,d):return diff(a,b)+diff(d,c)
def binary(ds,orders,b):
    spec=Design(ds,orders)
    d=original.OUT/b/ds/orders
    z=load(d/'checked.json')
    assert sha(d/'cases.csv')==z['tables']['cases']
    cases=collections.defaultdict(dict)
    with (d/'cases.csv').open()as f:
        for r in csv.DictReader(f):
            tag=(r['order'],r['key'])
            name=r['policy']+'.'+r['view']
            assert name not in cases[tag]and spec.data[tag]['service']==r['service']
            cases[tag][name]=r
    assert set(cases)==set(spec.tags)
    comparisons={}
    for v in 'AMN':
        comparisons[v+'.full-none']=diff(v+'.full',v+'.none')
        for w in ('past','matched','cohort','single','example'):
            comparisons[v+'.'+w+'-full']=diff(v+'.'+w,v+'.full')
        comparisons[v+'.past-matched']=diff(v+'.past',v+'.matched')
    comparisons['full_less_none.M-N']=interaction('M.full','M.none','N.full','N.none')
    comparisons['full_less_none.A-N']=interaction('A.full','A.none','N.full','N.none')
    comparisons['M.full-N.none']=diff('M.full','N.none')
    comparisons['M.full-A.full']=diff('M.full','A.full')
    comparisons['M.full-A.past']=diff('M.full','A.past')
    comparisons['N.none-A.past']=diff('N.none','A.past')
    output=collections.defaultdict(list)
    systems=sorted(cases[spec.tags[0]])
    for metric in ('method','joint','valid','declared','arguments'):
        mat={name:np.array([int(cases[t][name][metric])for t in spec.tags])for name in systems}
        for panel in ('all','earlier','latest'):
            for group,data in zip(['means','effects'],spec.analyze(mat,comparisons,panel)):
                output[group].extend(dict(model=b,metric=metric,**w)for w in data)
    extra=[]
    if ds=='ste':
        for name in systems:
            covered=collections.Counter(r['service']for tag in spec.tags for r in [cases[tag][name]]if int(r['method']))
            extra.append(dict(model=b,system=name,names_reached=len(covered),methods=sum(covered.values()),
                              max_per_name=max(covered.values(),default=0),keys=hx(sorted(covered))))
        output['coverage']=extra
    base=OUT/b/ds/orders;base.mkdir(exist_ok=False,parents=True)
    print('verified',put(base/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],tables={k:write(base/(k+'.csv'),v)for k,v in output.items()},
        pins={q.name:sha(q)for q in [Path(__file__),Path(original.__file__),d/'checked.json']})))
if __name__=='__main__':os.umask(0o077);binary(*sys.argv[1:])
