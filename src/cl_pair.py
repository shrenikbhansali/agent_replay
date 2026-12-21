"""Rehearsal of situations that require an exception. The constructor cannot read intent labels."""
from cl_catalog_cache import *
from cl_delta import training,COHORTS,probes
from pathlib import Path
from functools import lru_cache

M=4
SAME=('default','soft','anchor','oracle')
METHODS=('pair','live','uniform','noise','confirm','default','overlap','chance','repeat','soft','anchor','oracle','truekey','triple','own','mixed')
DISTINCT=tuple(x for x in METHODS if x not in SAME and x not in ('truekey','mixed'))
def order_units(info,ds,s):
    rng=roll('trials',ds,s)
    q=[j for j,r in enumerate(info['items'])if len(r['labels'])==1]
    rng.shuffle(q)
    assert len(q)>=3*N
    return q[:3*N]

def indexed(info,plan,indices):
    group={k:x[indices] for k,x in plan.items()if k in ('panels','maps','order')}
    subset=dict(catalog=info['catalog'],items=[info['items'][j]for j in indices])
    return subset,group

def choices_for(subset,group,panel):
    data=subset['items']
    ok=~np.array([x['blocked']for x in data])
    ok[~ok.any(1)]=True
    p=panel_votes(panel,group)
    order=group['order']
    selection=dict(pair=rank(p,order,ok),chance=rank(np.zeros_like(p),order,ok),overlap=rank(lexical(subset),order,ok))
    choices=[{k:subset['catalog'][a['service']][v[j]]for k,v in selection.items()}for j,a in enumerate(data)]
    return choices

def metadata(h,info,units):
    # The log index is used to locate the literal request and record provenance, never to assign its intent.
    primary={}
    lists=defaultdict(list)
    for n,j in info['rows']:primary.setdefault(j,n)
    for i,row in enumerate(h):
        if i%(B+REPLAY)>=B:continue
        _,service,keys,values,_,_,_=parse(row[0])
        if keys:lists[service].append((keys,values))
    components=[]
    for k,j in enumerate(units):
        n=primary[j];rec=info['items'][j];z=h[n]
        assert [z[1]]==rec['labels'] and z[3:]==('live','default')
        assert parse(z[0])[4]==rec['text']
        components.append(dict(i=n,unit=j,y=z[1],service=rec['service'],text=rec['text'],pre=rec['pre'],suf=rec['suf']))
    return components,lists

def make_bundle(ds,s,components,lists,picks,kind):
    assert kind in (*DISTINCT,'truekey')
    assert len(picks)==(3*N if kind=='triple'else N)
    method=kind if kind in ('overlap','chance','truekey')else 'pair'
    out=[]
    for j in range(N):
        for a in range(4):
            proto=min(a,2) if a!=3 else 0
            ix=j+proto*N if kind=='triple'else j
            req=components[ix];z=req['y'];uid=req['i']
            key=picks[ix][method]
            if kind=='own':key=' '.join(req['text'].splitlines())
            assert key and '\n'not in key
            r=roll('board-pair',ds,s,j,proto)
            src=lists[req['service']]
            for _ in range(1000):
                names,vals=r.choice(src)
                if key not in names:break
            else:raise RuntimeError('no board excluding key')
            k=r.randrange(4)
            names=names.copy();vals=vals.copy();names[k]=key
            vals[k]=(z+r.choice((1,2)))%3
            if kind in ('uniform','noise'):
                for h in range(4):
                    if h!=k or kind=='uniform':vals[h]=r.randrange(3)
            review=a==3 and kind!='uniform'
            if kind=='confirm'and not review:vals[k]=z
            goal=z if review else vals[k]
            suffix=req['suf']
            if review:
                assert suffix.endswith('\nCase: live. Route:')
                suffix=suffix[:-len('live. Route:')]+'review. Route:'
            text=substitute((req['pre'],names,[],suffix),vals)
            if kind=='repeat'or(kind=='live'and a==3):
                review=False;goal=z
                text=substitute((req['pre'],[],[],req['suf']),[])
                k=-1
            out.append(dict(text=text,goal=goal,index=uid,unit=req['unit'],role='review'if review else'live',y=z,
                            slot=k,block=j,position=a,key=key))
    assert len(out)==N*M
    return out

def selection(ds,model,s,full=False):
    prev,d=archive(ds,model,s)
    h=history(ds,s)
    info=prepare(h)
    assert d['catalog']==fp(info)and d['log']==fp(h)
    schedule=design_for(info,ds,s)
    units=order_units(info,ds,s)[:N*(3 if full else 1)]
    subset,group=indexed(info,schedule,units)
    with np.load(prev/'observed.npz')as f:
        # No other query type enters the selector.
        panel=f['panel'][units]
    choice=choices_for(subset,group,panel)
    components,lists=metadata(h,info,units)
    return prev,d,h,subset,group,choice,components,lists

def context(ds,model,s,full=False):
    prev,d,h,subset,group,choice,components,lists=selection(ds,model,s,full)
    assert len(components)==len(choice)
    return h,components,lists,choice

def rows_for(context,ds,s,kind,oracle_names=None):
    h,components,lists,choice=context
    if kind=='truekey':
        assert len(oracle_names)==N
        choice=[dict(truekey=v)for v in oracle_names]
    k='pair' if kind in SAME else kind
    return make_bundle(ds,s,components,lists,choice,k)

def permutation(ds,s):
    # Independently shuffle within the four views, then within each update.
    rng=roll('review_mix',ds,s)
    ix=[rng.sample(range(N),N)for _ in range(M)]
    return [M*ix[i][j]+i for j in range(N) for i in rng.sample(range(M),M)]

def trained(ds,s,h,extra,goal):
    l=stream(ds,s,'other',B)
    coord=permutation(ds,s)
    assert sorted(coord)==list(range(len(extra))) and len(goal)==len(extra)==N*M
    rows=[];labs=[]
    for i in range(N):
        plain=l[2*B*i:2*B*(i+1)]
        assert plain[:B]==h[i*(B+REPLAY):i*(B+REPLAY)+B]
        rows.extend(plain)
        labs.extend(np.eye(3)[[x[1]for x in plain]])
        for j in coord[M*i:M*(i+1)]:
            r=extra[j]
            rows.append((r['text'],-1,h[r['index']][2],r['role'],'added'))
            labs.append(goal[j])
    labs=np.array(labs)
    assert len(rows)==len(labs)==N*(2*B+M)and labs.min()>=-1e-10 and abs(labs.sum(1)-1).max()<1e-10
    return rows,labs

def soft_queries(examples):
    work=[x['text']for x in examples]
    same=[substitute(inspect_prompt(x['text']),[x['y']]*4)for x in examples]
    return dict(soft=work,agree=same)

def aux_targets(extra,probs):
    d=np.eye(3)[[x['y']for x in extra]]
    active=np.array([x['role']=='live'for x in extra])
    shown=np.array([inspect_prompt(r['text'])[2]for r in extra])
    mask=(d+np.eye(3)[shown].sum(1))>0
    y=project_face(d+probs['soft']-probs['agree'],mask)
    return dict(soft=probs['soft'],anchor=np.where(active[:,None],y,d))

