"""A portable language of score modifiers over a task's text, typed function menu and ordering.

The output of fitting is a JSON program over a finite rule language, implemented here by its
vectorized interpreter. Only request-local fields and the declared tool catalogue are available.
"""
from dataclasses import dataclass
from functools import lru_cache
from collections import Counter
import re,math
import numpy as np
from graph_engine import defs
STOP=set(('and the for you can are must should give like into your what that this with from have will '
          'using help then need want able could here some such would also how these those which make using '
          'there task tool function please input output model given use way used has').split())
def words(q):
    return [k for k in re.findall('[a-z0-9]+',q.lower())if len(k)>2 and k not in STOP]
def stem(k):
    if len(k)>=6:return k[:5]
    if len(k)>=4:return k.rstrip('s')
    return k
def alternatives(keys):
    return (list(keys),[stem(v)for v in keys])
@lru_cache(maxsize=8)
def dictionary(area):
    tools=defs(area)
    sets={}
    for name,tool in tools.items():
        nm=words(name);desc=words(tool['desc'])
        values=(nm,desc[:12],desc)
        rep={k+(('_stem')if i else ''):s for k,v in zip(('name','lead','spec'),values)
              for i,s in enumerate(alternatives(v))}
        sets[name]=rep
    cnt=Counter((k,w)for vals in sets.values()for k,y in vals.items()for w in set(y))
    rarity={(k,w):math.log((1+len(tools))/(f+.5))/math.log(1+len(tools))for (k,w),f in cnt.items()}
    return tools,sets,rarity
def relative(a):
    hi=a.max()
    return (hi-a)/max(1.e-8,hi-a.min())
def pool(rows,shape):
    names=tuple(r[0]for r in rows)
    assert len(set(names))==len(names)
    values=np.stack([x for k,x in rows],axis=-1).astype(np.float32)
    assert values.shape[:-1]==shape and np.isfinite(values).all()
    return names,values
def ranks(s):
    return (s[:,None]<s[None,:]).sum(axis=1)
def linked(a,incoming):
    return np.max(incoming*a[None,:],axis=1)
def positional(anchors,obs):
    x=anchors[:,None]
    y=anchors[None,:]
    d=y-x
    valid=obs[:,None]&obs[None,:]
    after=(d>0.)&valid
    before=(d<0.)&valid
    return after,before,d,valid
def rulebook(b,area):
    tools,sets,rarity=dictionary(area)
    menu=b.menu;size=len(menu)
    q0=words(b.q)
    seq=alternatives(q0)
    hits=[{w:np.array([i for i,t in enumerate(terms)if t==w])for w in set(terms)}for terms in seq]
    den=max(1,len(q0))
    N=[];E=[]
    pos=np.arange(size)
    mask=b.valid&(~np.eye(size,dtype=bool));has=mask|mask.T
    # These rules never see which operations are going to be selected.
    for key in ('name','lead','spec','name_stem','lead_stem','spec_stem'):
        q=hits[int(key.endswith('_stem'))]
        props=[]
        for name in menu:
            terms=sets[name][key]
            match=set(terms)&q.keys()
            count=len(match)
            wt=sum(rarity[key,w]for w in sorted(match))
            first=min((int(q[w][0])for w in match),default=0)
            last=max((int(q[w][-1])for w in match),default=0)
            # Resolve equal catalogue frequency by first mention.
            anchor=min(match,key=lambda w:(-rarity[key,w],q[w][0],w))if match else None
            rare=0. if anchor is None else rarity[key,anchor]
            ind=0. if anchor is None else float(q[anchor].mean())
            total=sum(len(q[w])for w in match)
            only=set(terms)
            bigrams=set(zip(terms,terms[1:]))
            bs=set(zip(seq[int(key.endswith('_stem'))],seq[int(key.endswith('_stem'))][1:]))
            phrase=len(bigrams&bs)
            props.append((count,wt,max(1,len(only)),first,last,ind,rare,total,phrase))
        n,tf,l,lo,hi,idx,r,t,big=np.array(props,dtype=float).T
        observed=n>0
        evidence=tf/l**.5
        k=ranks(evidence)
        funcs={'any':observed,'count':np.minimum(n,3.)/3.,'coverage':n/l,
               'match':n/l**.5,'best':r,'score':evidence,'phrase':big>0,
               'more':t>n,'leading':(k==0)&observed,'top':(k<b.n)&observed,
               'unique':(r>.70),'tail':observed&(hi>den*.7)}
        for name,val in funcs.items():N.append((key+'.'+name,val))
        for direction,valid in [('up',mask.T),('down',mask)]:
            a=linked(evidence,valid)
            for name,val in (('strength',a),('bridge',(a>0)&observed),('without',(a>0)&~observed)):
                N.append((key+'.'+direction+'.'+name,val))
        for name,z in [('best',idx),('first',lo),('last',hi)]:
            forward,backward,d,valid=positional(z,observed)
            adj=(np.where(forward,d,np.inf).min(axis=1)[:,None]==d)&forward
            pred=(np.where(forward,d,np.inf).min(axis=0)[None,:]==d)&forward
            # The scope is always the public candidate list, never the selected set.
            for op,val in (('forward',forward),('backward',backward),('close',forward/(1+np.abs(d))),
                     ('distance',valid*np.abs(d)/den),('next',adj),('previous',pred),('mutual',adj&pred)):
                E.append((key+'.'+name+'.'+op,val))
        st,_,d,both=positional(idx,observed)
        def send_out(v):return np.broadcast_to(v[:,None],(size,size))
        def receive(v):return np.broadcast_to(v[None,:],(size,size))
        for op,val in (('two',both),('starts',send_out(observed)),('ends',receive(observed)),
                 ('first',send_out(lo/den)),('last',receive(hi/den)),
                 ('forward_support',st*np.minimum(r[:,None],r[None,:])),
                 ('boundary',both&(hi[:,None]<lo[None,:]))):
            E.append((key+'.'+op,val))
        if key.endswith('_stem'):
            N.extend([(key+'.as_source',(mask&st).any(axis=1)),(key+'.as_sink',(mask&st).any(axis=0)),
                      (key+'.as_step',(mask&st).any(axis=0)&(mask&st).any(axis=1))])
    # Relational programs use public descriptors and the type graph.
    specs=[tools[k]for k in menu]
    selfloop=np.diag(b.valid)
    in0=mask.sum(axis=0);out=mask.sum(axis=1)
    both=(in0>0)&(out>0)
    vals=dict(sink=out==0,source=in0==0,internal=both,connected=has.any(axis=0),loop=selfloop,
             incoming=in0/size,outgoing=out/size,reach=has.sum(axis=0)/size,
             long=np.array([len(words(t['desc']))>20 for t in specs]),
             multi=np.array([len(t['inputs'])>1 or len(t['outputs'])>1 for t in specs]))
    for key,z in vals.items():
        N.append(('type.'+key,z))
        E.append(('type.'+key+'.src',np.broadcast_to(z[:,None],(size,size))))
        E.append(('type.'+key+'.dst',np.broadcast_to(z[None,:],(size,size))))
    E+=[('type.reverse',mask.T),('type.unique_parent',np.broadcast_to((in0==1)[None,:],mask.shape)),
        ('type.unique_child',np.broadcast_to((out==1)[:,None],mask.shape)),
        ('type.via',(mask.astype(int)@mask.astype(int))>0)]
    nk,nv=pool(N,(size,));ek,ev=pool(E,(size,size))
    return TextRules(nk,nv,ek,ev)
@dataclass
class TextRules:
    nk:tuple
    nodes:np.ndarray
    ek:tuple
    edges:np.ndarray
    def names(self,mode):
        assert mode in ('node','typed_tree')
        return self.nk if mode=='node'else self.ek
    def emit(self,program):
        def weights(names,v):
            assert set(v)<=set(names)
            return np.array([v.get(k,0)for k in names],dtype=np.float64)
        m=self.edges@weights(self.ek,program.get('typed_tree',{}))
        np.fill_diagonal(m,self.nodes@weights(self.nk,program.get('node',{})))
        return m
    def delta(self,mode,i,j):
        if mode=='node':
            assert i[0]==i[1]and j[0]==j[1]
            return self.nodes[i[0]].astype(float)-self.nodes[j[0]]
        assert i[0]!=i[1]and j[0]!=j[1]
        return self.edges[i].astype(float)-self.edges[j]
def run(program,b,area):return rulebook(b,area).emit(program)
def matrix(book,f):
    p=f.p
    keys=book[p.uids[0]].names(p.mode)
    assert all(book[u].names(p.mode)==keys for u in p.uids)
    a=np.stack([book[u].delta(p.mode,i,j)for u,i,j in p.pairs]).astype(float)
    return keys,a
def verify():
    from graph_store import recover
    from graph_engine import boards,AREACODES
    from agent_signals import problem
    import json
    rng=np.random.default_rng(285)
    prior=None
    for a in ['m','h']:
        area=AREACODES[a];bs=boards(area,'stream')
        pl=dict(list(recover('olmo1',a,'both').items())[:30])
        book={u:rulebook(bs[u],area)for u in pl}
        programs={}
        for mode in ['node','typed_tree']:
            p=problem(bs,pl,mode)
            class Fit:pass
            f=Fit();f.p=p
            names,A=matrix(book,f)
            programs[mode]={k:float(w)for k,w in zip(names,rng.normal(size=len(names)))if w>1.}
            code=json.loads(json.dumps(programs))
            values={u:run(code,bs[u],area)for u in book}
            actual=A@np.array([programs[mode].get(k,0.)for k in names])
            got=-p.gaps(values,0.)
            assert np.allclose(got,actual,rtol=1.e-12,atol=1.e-11),np.abs(got-actual).max()
            if prior:assert all(np.isfinite(run(prior,bs[u],area)).all()for u in pl)
            print(a,mode,len(names),len(actual),float(np.max(abs(got-actual))),flush=True)
        prior=programs
if __name__=='__main__':verify()
