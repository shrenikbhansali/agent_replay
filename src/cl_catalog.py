"""Infer prospective exceptions from action-only logs, before any use of intent annotations."""
from cl_transport import *
from cl_anchor import project_face
from itertools import product
import re,string

BASE=('consistent','panel','exclude','code','choice','lex','random')
EXTRA=('literal','usual','soft','anchor','oracle')
CAT=BASE+EXTRA
assert len(CAT)==12
def history(ds,seed):return stream(ds,seed,'other',REPLAY)
def normalize(s):return ' '.join(s.casefold().split())
def parse(text):
    pre,names,ys,suffix=inspect_prompt(text)
    service=pre.split('\nService: ',1)[1].split('\n',1)[0]
    x,role=suffix.removeprefix('\nCustomer: ').rsplit('\nCase: ',1)
    role=role.removesuffix('. Route:')
    assert role in ('live','review')
    return pre,service,names,ys,x,role,suffix
def prepare(h):
    # The only semantic fields read are visible prompt text and observed action.
    # The index in the batch identifies the replay portion as in 131.
    catalog=defaultdict(set);constraints=defaultdict(set);defaults=defaultdict(set)
    examples=[];presentation={};names={}
    for i,row in enumerate(h):
        if i%(B+REPLAY)>=B:continue
        text,y=row[:2]
        pre,service,keys,vals,x,role,suf=parse(text)
        catalog[service].update(keys)
        u=(service,normalize(x))
        if role!='live':continue
        if keys:
            constraints[u].update(k for k,v in zip(keys,vals)if v!=y)
        else:
            defaults[u].add(y)
            if u not in names:
                names[u]=len(names)
                presentation[u]=(pre,suf,x)
            examples.append((i,names[u]))
    assert len(examples)==N*AUG
    assert all(i//(B+REPLAY)==j//AUG for j,(i,_)in enumerate(examples))
    known={service:sorted(values)for service,values in catalog.items()}
    rec=[]
    for u,j in names.items():
        service,text=u
        keys=known[service];pre,suf,x=presentation[u]
        labels=sorted(defaults[u])
        avoid=[k in constraints[u]for k in keys]
        rec.append(dict(service=service,labels=labels,blocked=avoid,pre=pre,suf=suf,text=x))
        assert len(rec)==j+1
    sizes={len(k)for k in known.values()}
    assert len(sizes)==1 and 4<=next(iter(sizes))<=24
    return dict(catalog=known,items=rec,rows=examples)
def codebook():
    coords=np.array(list(product(range(3),repeat=2)))
    coeff=np.array([(a,b,k)for a,b,k in product(range(3),repeat=3)if a!=0 or b!=0])
    mat=(coeff[:,:2]@coords.T+coeff[:,2:])%3
    assert mat.shape==(24,9)and np.all((mat[:,:,None]==np.arange(3)).sum(1)==3)
    return mat
BOOK=codebook()

def design_for(data,ds,s):
    m=len(next(iter(data['catalog'].values())))
    size=(m+3)//4
    rem=4*size-m
    res=defaultdict(list)
    for a in data['items']:
        rng=roll('search',ds,s,a['service'],normalize(a['text']))
        shuffle=rng.sample(range(m),m)
        # Pad with names from earlier complete groups. No duplicates within a panel.
        pad=rng.sample(shuffle[:4*(size-1)],rem) if rem else []
        p=np.array(shuffle+pad).reshape(-1,4).tolist()
        for r in p:rng.shuffle(r)
        assert all(len(set(v))==4 for v in p)
        res['panels'].append(p)
        res['maps'].append([rng.sample(range(3),3)for _ in p])
        res['order'].append(shuffle)
        res['codes'].append(rng.sample(range(24),m))
    return {k:np.array(v)for k,v in res.items()}

def prompts(data,arr,kind):
    res=[]
    for i,a in enumerate(data['items']):
        keys=data['catalog'][a['service']]
        x=(a['pre'],keys,[],a['suf'])
        seq=arr['order'][i]
        ordered=[keys[j]for j in seq]
        if kind=='panel':
            for idx,abc in zip(arr['panels'][i],arr['maps'][i]):
                ids=[keys[j]for j in idx]
                for vals in abc[design()]:
                    res.append(substitute((a['pre'],ids,[],a['suf']),vals))
        elif kind=='code':
            rows=BOOK[arr['codes'][i]].T[:,seq]
            for row in rows:res.append(substitute((a['pre'],ordered,[],a['suf']),row))
        elif kind=='choice':
            body='\n'.join(f'{c}. {k}'for c,k in zip(string.ascii_uppercase,ordered))
            res.append('Choose the one category that best describes the customer request. Reply with just the letter of the correct category.\n'+body+'\nCustomer: '+a['text']+'\nAnswer:')
        else:raise ValueError(kind)
    return res

def panel_votes(prob,arr):
    n,m=arr['order'].shape
    g=arr['panels'].shape[1]
    v=prob.reshape(n,g,3,3)
    t=np.take_along_axis(v,arr['maps'][:,:,None,:],axis=3)
    diff=(t[:,:,1:,1:]-t[:,:,:1,1:]).reshape(n,g*4)
    rows=np.arange(n)[:,None]
    key=arr['panels'].reshape(n,g*4)
    val=np.zeros((n,m));ct=np.zeros((n,m))
    np.add.at(val,(rows,key),diff.clip(0.,1.))
    np.add.at(ct,(rows,key),1)
    assert ct.min()==1 and ct.max()<=2
    return val/ct

def code_votes(prob,arr):
    mat=BOOK[arr['codes']]
    return np.take_along_axis(prob[:,None,:,:],mat[...,None],axis=-1)[...,0].mean(-1)
def grams(x):
    s=' '+re.sub(r'[^a-z0-9]+',' ',x.casefold()).strip()+' '
    return {s[j:j+n]for n in (2,3,4)for j in range(len(s)-n+1)}
def lexical(data):
    table={k:grams(k)for group in data['catalog'].values()for k in group}
    out=[]
    for r in data['items']:
        q=grams(r['text'])
        out.append([2*len(q&table[k])/max(1,len(q)+len(table[k]))for k in data['catalog'][r['service']]])
    return np.array(out)
def rank(v,order,allowed=None):
    if allowed is not None:
        assert allowed.any(1).all()
        v=np.where(allowed,v,-np.inf)
    return order[np.arange(len(v)),np.take_along_axis(v,order,axis=1).argmax(1)]
def constrain(data,p,order):
    # Unit is a distinct normalized blank request within service. Leaving it out
    # removes its other occurrences too. Conflicting blanks do not vote.
    labels=np.array([a['labels'][0]if len(a['labels'])==1 else -1 for a in data['items']])
    blocked=np.array([x['blocked']for x in data['items']],bool)
    ok=~blocked;ok[~ok.any(1)]=True
    wt=np.where(ok,p,0.)
    row=np.arange(len(p))
    sid=np.array([a['service']for a in data['items']])
    mass=np.zeros((*p.shape,3))
    for service in sorted(set(sid)):
        for act in range(3):
            sel=(labels==act)&(sid==service)
            mass[sid==service,:,act]=wt[sel].sum(0)
            mass[sel,:,act]-=wt[sel]
    assert mass.min()>-1e-9
    vote=mass.argmax(-1)
    vote[np.isclose(mass.max(-1),0.,atol=1e-10)]=-1
    ties=(abs(mass-mass.max(-1,keepdims=True))<1e-9).sum(-1)>1
    # Accept any action tied at a positive maximum. Unknowns fall back to non-exclusion.
    actual=np.take_along_axis(mass,np.maximum(0,labels)[:,None,None],axis=2)[:,:,0]
    match=(labels[:,None]>=0)&(abs(mass.max(-1)-actual)<1e-9)&(actual>1e-10)
    elig=ok&match
    failed=~elig.any(1)
    elig[failed]=ok[failed]
    return dict(unambiguous=labels,blocked=blocked,allowed=ok,mass=mass,mode=vote,tied=ties,agree=match,
                eligible=elig,no_agree=failed,ambiguous=labels<0,empty=blocked.all(1))
def infer(data,arr,obs):
    p=panel_votes(obs['panel'],arr)
    c=code_votes(obs['code'],arr)
    order=arr['order']
    choice=np.take_along_axis(obs['choice'],np.argsort(order,axis=1),axis=1)
    lex=lexical(data)
    chk=constrain(data,p,order)
    which=dict(consistent=rank(p,order,chk['eligible']),panel=rank(p,order),
               exclude=rank(p,order,chk['allowed']),code=rank(c,order),choice=rank(choice,order),
               lex=rank(lex,order),random=order[:,0],uniform=rank(np.zeros_like(p),order,chk['eligible']))
    return which,dict(p=p,code=c,choice=choice,lex=lex,**chk)

def build(data,h,which,ds,s,arm):
    assert arm in (*CAT,'uniform')
    selected=which[arm if arm in (*BASE,'uniform')else 'consistent']
    samples=[]
    for index,j in data['rows']:
        rec=data['items'][j];keys=data['catalog'][rec['service']]
        k=int(selected[j])
        rng=roll('synthesis',ds,s,index)
        seq=rng.sample(range(len(keys)),len(keys))
        idx=[i for i in seq if i!=k][:3]
        slot=rng.randrange(4);idx.insert(slot,k)
        names=[keys[a]for a in idx]
        val=[rng.randrange(3)for _ in range(4)]
        text,y=h[index][:2]
        pre,service,empty,_,x,role,suf=parse(text)
        assert not empty and service==rec['service'] and role=='live'
        if arm=='literal':
            suf='\nCustomer: '+keys[k]+'\nCase: live. Route:'
        src=(pre,names,[],suf)
        prompt=substitute(src,val)
        samples.append(dict(index=index,unit=j,text=prompt,key=k,slot=slot,target=val[slot],
                            payload=val,fallback=y))
    return samples
def training_targets(rows,prior,agree):
    default=np.eye(3)[[x['fallback']for x in rows]]
    val=np.array([x['payload']for x in rows])
    mask=(default+np.eye(3)[val].sum(1))>0
    return dict(soft=prior,anchor=project_face(default+prior-agree,mask),usual=default)
def simple(rows):return np.eye(3)[[x['target']for x in rows]]
def consistency_queries(rows):
    q=[substitute(inspect_prompt(x['text']),[x['fallback']]*4)for x in rows]
    return dict(soft=[x['text']for x in rows],agree=q)

