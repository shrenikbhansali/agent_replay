"""Budget sensitivity of a single trajectory. No additional model selection or simulated outcomes."""
import os,sqlite3,sys,csv,itertools,collections
import compare809 as base
from compare809 import ROOT,Path,np,load,sha,put,write,bootweights,AGENTS
OUT=ROOT/'results/program/831'
DOC=ROOT/'notes/831_pre.md'
FIELDS=('joint','method','arguments','valid','tokens','inputs')
TIMES=('before','after')
SCHEMES=('random','early','late')
def schedule(p,label):
    if label=='random':return np.array([p,p])
    v=np.array([min(2*p,1),max(0,2*p-1)])
    return v if label=='early'else v[::-1]
def cross(z):
    delta=z[...,1]-z[...,0]
    keep=(z[...,0]<0)&(z[...,1]>0)
    return np.divide(-z[...,0],delta,out=np.full_like(delta,np.nan,dtype=float),where=keep)
def data(m):
    f=base.OUT/m;z=load(f/'checked.json');assert z['model']==m
    def fetch(k):
        path=f/(k+'.csv');assert z['files'][k]==sha(path)
        with path.open()as q:yield from csv.DictReader(q)
    apis={};by={};novel={}
    for r in fetch('cases'):
        p=r['fit'];d='LE'if p.startswith('L')else'RE'
        if r['view']not in ('D',d):continue
        k=int(r['release']),r['api'],r['key']
        ig=(p,r['when'],int(r['view']==d))
        assert ig not in by.setdefault(k,{})
        by[k][ig]=[float(r[t])for t in FIELDS]
        assert apis.setdefault(k[1],int(r['source']))==int(r['source'])
        t=(not int(r['seen'])and not int(r['empty']))
        assert novel.setdefault(k,t)==t
    assert len(by)==1792 and len(apis)==50
    names,draws=bootweights([dict(api=a,source=v)for a,v in apis.items()])
    check={(x['group'],x['fit'],x['when'],x['view']):x for x in fetch('means')}
    for g in ('all','all_novel'):
        parts=collections.defaultdict(lambda:collections.defaultdict(list))
        for k,row in by.items():
            if g!='all'and not novel[k]:continue
            parts[k[0]][k[1]].append([[[row[p,t,v]for v in (0,1)]for t in TIMES]for p in AGENTS])
        contrib=np.zeros((50,len(AGENTS),2,2,len(FIELDS)))
        sizes=0
        for t in parts:
            for a,x in parts[t].items():
                contrib[names[a]]+=np.mean(x,axis=0)/len(parts)/len(parts[t])
                sizes+=len(x)
        avg=contrib.sum(axis=0)
        for j,p in enumerate(AGENTS):
            for i,t in enumerate(TIMES):
                for l,h in enumerate(('D','LE'if p[0]=='L'else'RE')):
                    r=check[g,p,t,h]
                    assert sizes==int(r['n'])and np.allclose(avg[j,i,l],[float(r[k])for k in FIELDS],rtol=1.e-11,atol=1.e-11)
        yield g,sizes,contrib,draws
def evaluate(m):
    results=collections.defaultdict(list)
    for g,n,c,boot in data(m):
        allpop=g=='all'
        avg=c.sum(axis=0)
        for p in np.arange(21)/20:
            curves={}
            for s in SCHEMES:
                q=schedule(p,s);assert np.isclose(q.mean(),p)and np.min(q)>=0 and np.max(q)<=1
                prompt=np.stack((1-q,q),axis=1)/2
                point=np.einsum('itvh,tv->ih',avg,prompt)
                for i,f in enumerate(AGENTS):
                    results['means'].append(dict(model=m,group=g,n=n,p=p,priority=s,fit=f,
                          **dict(zip(FIELDS,point[i],strict=True))))
                    curves[f,s]=point[i,0]
            assert all(abs(curves[f,'random']-(curves[f,'early']+curves[f,'late'])/2)<1e-11 for f in AGENTS)
        def compare(label,u):
            r=dict(model=m,group=g,n=n,contrast=label,value=u.sum(),lo='',hi='')
            if allpop:r['lo'],r['hi']=np.quantile(boot@u,[.025,.975])
            results['effects'].append(r)
        def value(f,s):
            a=c[:,AGENTS.index(f),:,:,0]
            q=schedule(.5,s)if s!='direct'else np.zeros(2)
            return np.einsum('ntv,tv->n',a,np.stack((1-q,q),axis=1))/2
        for fit in AGENTS:
            x=value(fit,'early')
            for k in ('random','late'):
                compare(fit+'.early-'+fit+'.'+k,x-value(fit,k))
            compare(fit+'.early-D.direct',x-value('D','direct'))
        for x,y in [('BE','BW'),('BE','RE'),('BE','D'),('BW','RE')]:
            compare(x+'.early-'+y+'.early',value(x,'early')-value(y,'early'))
        for joint,broad in [('RE','BE'),('RE','BW'),('RE','D'),('LE','BE'),('RW','BW')]:
            u=c[:,AGENTS.index(joint),:,:,0].mean(axis=1)-c[:,AGENTS.index(broad),:,:,0].mean(axis=1)
            if broad=='D':
                d=c[:,AGENTS.index('D'),:,:,0].mean(axis=1)
                u+=d-d[:,:1]
            ends=u.sum(axis=0)
            point=float(cross(ends))
            if np.isfinite(point):assert 0<point<1 and abs((1-point)*ends[0]+point*ends[1])<1.e-12
            r=dict(model=m,group=g,n=n,specialist=joint,base=broad,d0=ends[0],d1=ends[1],p=point if np.isfinite(point)else'',count='',lo='',hi='')
            if allpop:
                sim=cross(boot@u);keep=sim[np.isfinite(sim)];r['count']=len(keep)
                if len(keep):r['lo'],r['hi']=np.quantile(keep,[.025,.975])
            results['crossings'].append(r)
    return results
def main(m):
    assert np.allclose(cross(np.array([[-1.,1.],[-3.,1.]])),[.5,.75])
    assert np.isnan(cross(np.array([1.,-1.])))
    path=base.OUT/m/'checked.json'
    sig=sha(path);tables=evaluate(m);assert sha(path)==sig
    folder=OUT/m;folder.mkdir(parents=True,exist_ok=False)
    print('verified',put(folder/'checked.json',dict(source=sig,model=m,job=os.environ['SLURM_JOB_ID'],
         code=sha(Path(__file__)),plan=sha(DOC),files={n:write(folder/(n+'.csv'),v)for n,v in tables.items()})))
if __name__=='__main__':
    os.umask(0o077)
    for m in sys.argv[1:]:main(m)
