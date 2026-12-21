"""306 | Closed text interface to a filtered WebShop environment. Produces traces and decision records."""
from dataclasses import dataclass
from pathlib import Path
from shop_backend import pages,apply
from shop_queries import METHODS,filename
from shop_world import stripped,words,norm,read,write,sha,OUT,ROOT
from collections import Counter
import math,re
STOPS=set('a am an the or and i you hi there can with if of for to me is that my this it it s its in very are want like need find must be should some would preferably prefer get buy have has on size looking please could which at also by so from we as will do all any just these th'.split())
MODES=('search','open','select')
def encode(x):return ' '.join(x.split())
def stem(x):
    if len(x)>4 and x.endswith('ies'):return x[:-3]+'y'
    if len(x)>3 and not x.endswith('ss') and x.endswith('s'):return x[:-1]
    return x
def parts(x):return [stem(t)for t in words(x)if t not in STOPS]
def limit(msg):
    m=re.search(r', and price lower than ([\d.]+) dollars$',msg)
    return float(m.group(1)) if m else math.inf
def priced(price,upper):
    vals=[float(x)for x in re.findall(r'\$([0-9.]+)',price)]
    assert vals and len(vals)<=2 and all(v>=0. for v in vals)
    a,b=min(vals),max(vals)
    return (float(a>upper),float(b<=upper),float(.5*(a+b)>upper),
         1./(1.+.01*a),min(a/max(1.,upper),2.)*.5,1./(1.+.01*b))
def grams(x):return set(zip(x,x[1:]))
def overlap(src,other,keep=False):
    a=words(src)if keep else parts(src)
    b=words(other)if keep else parts(other)
    common=set(a)&set(b)
    m=len(common)
    r=m/max(1,len(set(a)));p=m/max(1,len(set(b)))
    z=len(grams(a)&grams(b));total=max(1,len(grams(a)))
    y=set(v for v in a if any(c.isdigit()for c in v))
    head=set(b[:4])
    first=next((i for i,v in enumerate(b)if v in common),100)
    phrase=float(bool(b) and (' '+' '.join(b)+' ')in(' '+' '.join(a)+' '))
    return (r,p,m/max(1,len(set(a))*len(set(b)))**.5,m/(m+2.),float(m>0),float(m>=2),float(m>=3),float(p>=1),
           float(r>=1),z/total,z/(z+1.),float(z>0),len(y&common)/max(1,len(y)),float(bool(y-common)),1./(1.+first),
           len(head&common)/max(1,len(head)),float(bool(b and b[0]in common)),phrase,1./(1.+len(b)),min(len(b),18)/18.)
def match(msg,text,upper,price,rank,kind):
    item=kind=='open';sel=kind=='select'
    q=stripped(msg)
    f=overlap(q,text,sel)
    v=overlap(q,text,not sel)
    g=priced(price,upper)if item else (0.,)*6
    k=(float(rank==0),1./(rank+1.),float(rank<=2),float(rank<=4),float(rank==1),max(0.,1.-rank/10.))
    features=(*f,*v,*g,*k)
    if sel:
        # Selecting an option favors a longer contiguous match and precision. Resolve ties by DOM order.
        value=4.*f[17]+1.5*f[1]+f[3]+f[10]+.2*v[1]+.1*k[1]
    elif item:
        value=f[0]+.15*f[1]+.2*f[9]+.32*k[1]-.95*g[0]-.15*g[2]+.1*f[12]+.12*v[0]
    else:value=k[1]
    return value,features
def ranked_features(pairs):
    raw=list(zip(*(t[1]for t in pairs)))
    m=list(map(max,raw));a=[sum(row)/len(row)for row in raw]
    rows=[]
    for score,f in pairs:
        rows.append((*f,*[float(v==b and v>u+1.e-9)for v,b,u in zip(f,m,a)]))
    return rows

@dataclass(frozen=True)
class Decision:
    key:tuple
    kind:str
    uid:str
    texts:tuple
    ids:tuple
    rank:tuple
    feats:tuple
    naive:tuple
    obs:tuple
    def __post_init__(self):
        assert len(self.texts)==len(self.ids)==len(self.feats)==len(self.naive)==len(self.obs)==len(self.rank)>0
        assert len(set(self.ids))==len(self.ids)
def prompts(msg,kind,choices):
    task=encode(msg)[:640]
    one={'open':'Would this listing satisfy the request?','search':'Will this search retrieve the requested item?',
       'select':'Is this choice consistent with the request?'}[kind]
    p={'open':'Listing','search':'Search terms','select':'Product option'}[kind]
    return tuple(f'Request: {task}\n{p}: {encode(z)[:560]}\n{one} Answer yes or no.\nAnswer:'for z in choices)
def unique(vals):return list(dict.fromkeys(vals))
def collect(key,kind,u,msg,ids,ranks,desc,obs,rows,extra=None):
    fields=ranked_features(rows)
    if extra is not None:fields=[(*a,*b)for a,b in zip(fields,extra)]
    return Decision(key,kind,u,prompts(msg,kind,desc),tuple(ids),tuple(ranks),tuple(fields),tuple(s for s,x in rows),tuple(obs))

class Browser:
    def __init__(self,split,limit_n=0):
        self.split=split
        self.tasks,self._goods=pages(split)
        self.uids=list(self.tasks)
        if limit_n:self.uids=self.uids[:limit_n]
        self.sigs={k:sha(filename(split,k))for k in ('items','tasks','metadata')}
    def query(self,u):
        t=self.tasks[u];msg=t['instruction'];forms=t['forms']
        names=[];seen=set()
        for k in METHODS:
            if forms[k]not in seen:names.append(k)
            seen.add(forms[k])
        values=[forms[k]for k in names];ranks=[METHODS.index(k)for k in names]
        rows=[match(msg,v,0.,'',j,'search')for v,j in zip(values,ranks)]
        a=len(parts(stripped(msg)))
        extra=[tuple(float(k==name)*ft for name in METHODS for ft in (1.,float(a<6),float(a>10),float(any(c.isdigit()for c in stripped(msg)))))for k in names]
        return collect((u,'search'),'search',u,msg,names,ranks,values,values,rows,extra)
    def result(self,u,name):
        t=self.tasks[u];msg=t['instruction'];upper=limit(msg)
        keys=t['results'][name]
        if not keys:return None
        titles=[self._goods[k]['title']for k in keys]
        price=[self._goods[k]['price']for k in keys]
        values=[v+' ('+p+')'for v,p in zip(titles,price)]
        rows=[match(msg,v,upper,p,j,'open')for j,(v,p)in enumerate(zip(titles,price))]
        return collect((u,'open',name),'open',u,msg,keys,range(len(keys)),values,titles,rows)
    def inspect(self,u,name,k):
        t=self.tasks[u];msg=t['instruction']
        assert k in t['results'][name]
        d=self._goods[k]
        turns=[]
        for group,vals in d['options'].items():
            if not vals:continue
            items=unique(vals)
            z=[match(msg,v,0.,'',j,'select')for j,v in enumerate(items)]
            # Retain the first displayed value and up to five strongest literal alternatives.
            ranks=sorted(set([0]+sorted(range(len(z)),key=lambda i:-z[i][0])[:5]))
            choices=[items[j]for j in ranks]
            desc=[group+' = '+v+' for '+d['title'][:140] for v in choices]
            turns.append(collect((u,'select',k,group),'select',u,msg,choices,ranks,desc,choices,[z[i]for i in ranks]))
        return turns
    def execute(self,u,series):
        assert series
        q=series[0];assert q in self.tasks[u]['forms']
        trace=[['search',q,self.tasks[u]['forms'][q]]]
        if len(series)>1:
            k=series[1]
            trace.append(['open',k])
            groups=[a for a,b in self._goods[k]['options'].items()if b]
            assert len(series)==2+len(groups)
            trace.extend(['select',g,v]for g,v in zip(groups,series[2:]))
            trace.append(['commit'])
        apply(self.tasks[u],self._goods,trace)
        return trace
    def run(self,ids,decide):
        # decide receives only the next legal decisions. Exits are terminal.
        ids=list(ids)
        def take(ds):
            if not ds:return []
            out=list(decide(ds))
            assert len(ds)==len(out)and all(0<=i<len(d.ids)for d,i in zip(ds,out))
            return [d.ids[i]for d,i in zip(ds,out)]
        chosen=take([self.query(u)for u in ids])
        series={u:[k]for u,k in zip(ids,chosen)}
        results=[s for u,q in series.items()if(s:=self.result(u,q[0]))is not None]
        turns=[]
        for d,k in zip(results,take(results)):
            u=d.uid;series[u].append(k)
            turns.extend(self.inspect(u,series[u][0],k))
        for d,v in zip(turns,take(turns)):series[d.uid].append(v)
        return {u:self.execute(u,s) for u,s in series.items()}

def traces(name):return OUT/(name+'_actions.json')
def publication(name):return OUT/(name+'_seal.json')
def publish(world,name,seq,files,info):
    assert set(seq)==set(world.uids)
    assert not publication(name).exists()and not traces(name).exists()
    digest=write(traces(name),seq)
    assets={p.name:sha(p)for p in map(Path,files)}
    return write(publication(name),dict(name=name,split=world.split,count=len(seq),source=assets,inputs=world.sigs,trace=digest,info=info))
def ingredients():
    return [ROOT/'src'/(k+'.py')for k in ('shop_world','shop_queries','shop_backend','shop_action')]+[ROOT/'notes/306_search_pre.md']
def plain(name='specific',item='first',select='lex',requests=None):
    def decide(ds):
        def best(d):
            if d.kind=='search':
                if name in d.ids:return d.ids.index(name)
                return d.obs.index(requests[d.uid]['forms'][name])
            how=item if d.kind=='open'else select
            if how=='first':return 0
            assert how=='lex'
            return max(range(len(d.ids)),key=d.naive.__getitem__)
        return [best(d)for d in ds]
    return decide
def baseline():
    import time
    w=Browser('dev');tic=time.monotonic()
    for query in METHODS:
        for mode in ['first','lex']:
            key=f'base306_{query}_{mode}'
            seq=w.run(w.uids,plain(query,mode,requests=w.tasks))
            print(key,publish(w,key,seq,ingredients(),dict(query=query,item=mode,options='lex')),round(time.monotonic()-tic,2),flush=True)
    key='base306_literal'
    print(key,publish(w,key,w.run(w.uids,plain(select='first')),ingredients(),dict(query='specific',item='first',options='first')),flush=True)
if __name__=='__main__':baseline()
