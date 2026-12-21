"""Online replay under uncertainty about which key matched. No task or intent labels."""
from cl_calendar import N,B,ORDERS,roll,fp,make
from cl_catalog import parse
from cl_address import substitute
from collections import defaultdict,Counter

ARMS=('entailed','literal','evidence','unpaired','single','uniform','nonempty','oracle')
BLOCKED=tuple(range(len(ORDERS)))
EXTRA=2

def infer(events):
    """Events are tuples of (arrival index, assignment dictionary, mode, observed action)."""
    ordinary=[(i,y)for i,b,r,y in events if r=='review'or y not in b.values()]
    if not ordinary:return None
    proof,y=ordinary[0]
    if any(v!=y for _,v in ordinary):return None
    need=[];reject=set()
    for i,b,r,v in events:
        if r!='live':continue
        if v!=y:need.append((i,{k for k,z in b.items()if z==v}))
        else:reject.update(k for k,z in b.items()if z!=y)
    if not need:return None
    keep=set.intersection(*(h for i,h in need))-reject
    if not keep:return None
    return y,proof,need[0][0],tuple(sorted(keep))

def review(text):
    head,tail=text.rsplit('\nCase: live.',1)
    return head+'\nCase: review.'+tail

class History:
    def __init__(self):
        self.past=[]
        self.events=defaultdict(list)
        self.candidates={}
        self.names=defaultdict(lambda:defaultdict(set))
        self.nonempty=[];self.reviews=[]
        self.oracle={}
    def observe(self,text,y,privileged=None):
        pre,g,keys,values,x,r,suffix=parse(text)
        i=len(self.past);self.past.append((text,y,r))
        if keys:self.nonempty.append(i)
        if r=='review':self.reviews.append(i)
        for k,v in zip(keys,values):self.names[g][k].add(v)
        self.events[g,x].append((i,dict(zip(keys,values)),r,y))
        found=infer(self.events[g,x])
        if found:self.candidates[g,x]=found
        else:self.candidates.pop((g,x),None)
        if privileged is not None:
            assert privileged!=y and r=='live'
            self.oracle[i]=privileged
    def raw(self,i):
        text,y,r=self.past[i]
        return text,y,i,r,'repeated'
    def draw(self,kind,rng):
        """Return two training examples and a record of the supporting past observations."""
        assert self.past and kind in ARMS
        if kind=='oracle'and self.oracle:
            i=rng.choice(list(self.oracle))
            a=self.raw(i)
            return [a,(review(a[0]),self.oracle[i],i,'review','historical')],dict(type=kind,witness=i)
        if kind in ('oracle','uniform','nonempty')or not self.candidates:
            choices=self.nonempty if kind=='nonempty'and self.nonempty else range(len(self.past))
            i,j=rng.sample(choices,2)if len(choices)>1 else [choices[0]]*2
            return [self.raw(i),self.raw(j)],dict(type='resample',witness=i)
        g,x=u=rng.choice(list(self.candidates))
        y,proof,i,options=self.candidates[u]
        a=self.raw(i)
        record=dict(type=kind,witness=i,default=y,proof=proof,keys=list(options),source=fp(self.events[u]))
        if kind=='evidence':return [self.raw(proof),a],record
        if kind=='literal':return [a,(review(a[0]),y,i,'review','historical')],record
        k=rng.choice([h for h in range(3)if h!=y])
        names=self.names[g]
        other=rng.sample(sorted(set(names)-set(options)),4-len(options))
        keys=other+list(options)
        rng.shuffle(keys)
        b={key:rng.choice(sorted(names[key]))for key in other}
        b.update({key:k for key in options})
        if kind=='single':
            guess=rng.choice(options)
            for key in options:
                if key!=guess:b[key]=rng.randrange(3)
            record['guess']=guess
        pre,_,_,_,_,_,suf=parse(a[0])
        text=substitute((pre,keys,[],suf),[b[key]for key in keys])
        follow=self.raw(rng.choice(self.reviews))if kind=='unpaired'else(review(text),y,i,'review','historical')
        return [(text,k,i,'live','hypothetical'),follow],record

def extras(ds,s,steps,kind):
    # Each step iterator yields ONLY B prompts and actions, plus flags in the privileged branch.
    assert kind in ARMS
    h=History()
    for step,block in enumerate(steps):
        rng=roll('online',ds,s,step)
        if step:
            rows,d=h.draw(kind,rng)
            assert all(0<=z[2]<len(h.past)for z in rows)
        else:rows=[];d=dict(type='start',witness=-1)
        d.update(step=step,eligible=len(h.candidates),past=len(h.past))
        yield rows,d
        for obs in block:h.observe(*obs)

def history(rows,oracle=None):
    for t in range(N):
        part=rows[2*B*t:2*B*t+B]
        if oracle is None:yield [v[:2]for v in part]
        else:yield [(*v[:2],oracle[v[2]] if v[4]=='change'else None)for v in part]

def assemble(ds,s,sched,kind,prepared=None,return_raw=False):
    assert sched in BLOCKED
    rows,info=make(ds,s,'other',sched,prepared)
    oracle=None
    if kind=='oracle':
        from cl_delta import default,data
        oracle={x[0]:default(x)for x in data(ds,s,'new','train')}
    log=[];full=[]
    for t,(add,d)in enumerate(extras(ds,s,history(rows,oracle),kind)):
        block=rows[2*B*t:2*B*(t+1)]
        full+=block
        full+=add if t else block[B:B+EXTRA]
        log.append(d)
    assert len(full)==N*(2*B+EXTRA)and len(log)==N
    if return_raw:return full,log,rows
    info.update(method=kind,original=fp(rows),evidence=fp(log),
               eligible=[log[(i+1)*N//4-1]['eligible']for i in range(4)],
               support=dict(Counter(x['type']for x in log)),
               uncertainty=dict(Counter(str(len(x['keys']))for x in log if 'keys'in x)))
    return full,info
