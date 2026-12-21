"""Explain a trace chosen solely by activation and quantify the two-stratum contrast."""
from grade470 import SEEDS,TYPES,FULL,OUT,load,read,write,sha,Path,MEASURES,cells_array,contrasts,csvfile,np
import os,csv,itertools
D=OUT/'scores'
def trace(z):
    doc=load()
    rows=read(OUT/'seal.json')['rows']
    index={(p['k'],p['b'],p['w'],p['m'],p['u']):p for p in rows}
    k=SEEDS[0]
    b,u=next((b,u)for b in TYPES for u in doc['bundles'][b]['ids'][:24]if index[k,b,'F','F',u]['choices']['F'][0])
    i=np.where((z['bundle']==b)&(z['uid']==u))[0]
    assert len(i)==1 and z['seed'][0]==k
    out=[]
    for j,tag in enumerate(z['arm']):
        w,m,p=tag
        r=index[k,b,w,m,u]
        active,pick,_,_,fallback=r['choices'][p]
        gen=r['gen'];l=['0','1',p if active else '2']
        args=[gen[s]for s in l]
        assert z['inp'][0,j,i[0]]==sum(x['inp']for x in args)
        out.append(dict(tag=tag,k=k,skill=b,uid=u,active=active,chosen=pick,base=fallback,
             executable=sum(v['status']=='ok'for v in args),**{a:int(z[a][0,j,i[0]])for a in ('S','C','inp','out','train_in','train_out','padded')}))
    return out
def stratum(z,fx,g,k):
    labels=sorted(set(g));C=len(labels)
    T=z['focused'].astype(bool)
    rng=np.random.default_rng(479)
    w=rng.multinomial(C,np.ones(C)/C,size=10000)
    def means(mask):
        t=np.array([(g==y)&mask for y in labels])
        n=w@t.sum(1)
        assert (n>0).all()
        vals=np.stack([fx[a]for a in k],1)
        return vals[mask].mean(0),(w@(t@vals))/n[:,None]
    a,b=means(T);c,d=means(~T)
    L,H=np.quantile(b-d,[.025,.975],axis=0)
    return [dict(contrast=key,nclusters=C,focused=a[j],outside=c[j],delta=a[j]-c[j],low=L[j],high=H[j])for j,key in enumerate(k)]
def run():
    report=read(D/'report.json')
    assert report['seal']==sha(OUT/'seal.json')and all(sha(D/f)==v for f,v in report['files'].items())
    z=dict(np.load(D/'cube.npz',allow_pickle=False));assert list(z['arm'])==FULL
    x=cells_array(z);f=contrasts(x)
    keys=[ctrl+'_'+v+'_'+m for ctrl in 'RN'for v in ['S','C','valid']for m in ('full','W','M','H','WM','WH','MH','WMH')]
    d=OUT/'examples';d.mkdir(exist_ok=True)
    csvfile(d/'trace.csv',trace(z))
    for v in ('db','bundle'):csvfile(d/(v+'.csv'),stratum(z,f,z[v],keys))
    print('outputs',write(d/'audit.json',dict(source=sha(D/'report.json'),code=sha(Path(__file__)),files={p.name:sha(p)for p in d.glob('*.csv')})))
if __name__=='__main__':os.umask(0o077);run()
