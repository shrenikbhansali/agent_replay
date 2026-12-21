"""Audit full names, current constraints, old preference recoverability and service execution."""
from cl_shared import *
from cl_delta_report import save,grouped,DEST
import argparse,math
RULES=('name','length','prob','first','greedy','rank')
SIZES=(1,2,4,8,16)
def audit(m,s,h,k):
    p=locate(m,s,h,k,schedule)
    a=load(p/'complete.json')
    assert tuple(a[key] for key in ('model','seed','h','arm'))==(m,s,h,k)
    assert a['schedule']==schedule and a['corpus']==sha(FEED)and a['proof']==sha(PROOF)
    assert all(sha(p/'code'/t)==x for t,x in load(p/'hashes.json').items())
    assert a['answers']==sha(p/'answers.json')and a['scores']==sha(p/'scores.npz')
    assert a['adapter']==sha(p/'adapter/adapter_model.safetensors')
    assert sha(p/'curve.npy')==a['curve']
    arr=np.load(p/'curve.npy',allow_pickle=False)
    assert arr.shape==(N,2)and np.isfinite(arr).all()
    y=proof(s,h,k,schedule);log=training(s,h,k,schedule)
    assert y['train']==fp(log)==a['train']['fp']and a['train']['rows']==len(log)==int(y['rows'])
    assert a['train']['batches']==a['counts']['steps']==N
    assert a['train']['tokens']==a['counts']['train'] and a['train']['pad']==a['counts']['train_padded']
    if k!='warm':
        old=locate(m,s,h,'warm',schedule)
        assert a['parent']==old.name and a['parent_sha']==sha(old/'complete.json')
        assert load(old/'hashes.json')==load(p/'hashes.json')and a['reload']<.2
    other=proof(s,1-h,k,schedule)
    assert y['prompts']==other['prompts']and ((y['train']==other['train'])==(k not in ('warm','replay')))
    questions=tests(s)
    assert a['prompts']==fp([q['request']for q in questions])and y['eval']==a['eval']==test_fp(s)
    c=load(p/'answers.json')
    words=c['words'];ids=c['ids'];cut=np.array([a['eos'] not in z for z in ids])
    assert len(words)==len(ids)==len(questions)==4096
    assert all(0<len(v)<=40 for v in ids)and cut.sum()==a['generated']['truncated']
    assert all(len(v)==40 for v,x in zip(ids,cut)if x)
    with np.load(p/'scores.npz',allow_pickle=False) as v:data=dict(v)
    assert all(np.isfinite(v).all()and len(v)==len(questions)for v in data.values())
    assert a['scoring']['rows']==2*len(words)and np.all(data['full']<.01)and np.all(data['length']>1)
    assert np.all(data['skips']<data['length'].min(1))
    cost=dict(model=m,seed=s,h=h,arm=k,run=p.name,seconds=a['seconds'],train_s=a['train_s'],decode_s=a['decode_s'],
        score_s=a['probe_s'],peak=a['peak_mib'],truncated=int(cut.sum()),eligible=len(words),
        scored=a['train']['scored'],reload=a.get('reload',0),**a['counts'])
    return cost,dict(words=words,ids=ids,cut=cut,**data)
def output(offers,word,truncated):
    assert len({clean(o[0])for o in offers})==2
    if truncated:return -1
    return next((i for i,t in enumerate(offers)if clean(word)==clean(t[0])),-1)
def decision(s,z):
    tab=tests(s)
    greed=np.array([output(q['options'],w,c)for q,w,c in zip(tab,z['words'],z['cut'])])
    full=z['full'].astype(np.float64)
    ll=full[:,1]-full[:,0]
    n=full/z['length']
    first=z['first'].astype(np.float64)
    return dict(name=ll,length=n[:,1]-n[:,0],first=first[:,1]-first[:,0],
        prob=np.tanh(ll/2),greedy=np.select([greed==1,greed==0],[1.,-1.],0.),rank=np.sign(ll)),greed
def assess(m,s,h,k,z):
    actions,choice=decision(s,z)
    rows=tests(s)
    user=policy(s,h)
    bypair=[];raw=[]
    for i in range(0,len(rows),2):
        t=rows[i];options=t['options']
        assert t['flip']==0 and rows[i+1]['flip']==1 and t['options']==rows[i+1]['options']
        high=user[t['user'],t['domain']]
        target=booking(options,high)
        correct=int(target==options[1][0])
        base=dict(model=m,seed=s,h=h,arm=k,team=t['team'],domain=t['domain'],view=t['view'],user=t['user'],
                  pair=t['pair'],city=t['city'],rating=high,truth=correct)
        y=choice[i:i+2]
        use=y>=0
        legal=np.array([u>=0 and bool(options[u][3]) for u in y])
        ok=y==correct
        want=high+1
        loss=[abs(options[u][want]-options[correct][want])if v else 0. for u,v in zip(y,legal)]
        stats=dict(success=ok.mean(),both=ok.all(),valid=use.mean(),eligible=legal.mean(),
                   invalid=(~use).mean(),unavailable=(use&~legal).mean(),loss=1-ok.mean(),
                   regret_n=len([v for v in legal if v]),regret_total=sum(loss),
                   switched=(y[0]!=y[1]),both_valid=use.all(),accepted=np.mean(y==0))
        for name,x in actions.items():
            pred=x[i:i+2]>0
            if name=='greedy':continue
            stats[name+'_both']=(pred==correct).all()
            stats[name+'_chosen']=int(np.mean(x[i:i+2])>0)==correct
        bypair.append(dict(**base,**stats))
        for j in (i,i+1):
            raw.append(dict(**base,flip=j-i,answer=z['words'][j],truncate=int(z['cut'][j]),
                       choice=choice[j],**{key:float(e[j])for key,e in actions.items()}))
    return bypair,raw,actions
def calibrate(s,obs):
    """Agent-side numeric access limited to chosen menu prefix of calibration observations."""
    q=tests(s)
    clients=register(s)['old']
    calib=[j for j,t in enumerate(q)if t['view']=='cal']
    assert len(calib)==512
    assert [(q[j]['user'],q[j]['domain'],q[j]['pair'],q[j]['flip'])for j in calib]==list(product(clients,DOMAIN,range(16),range(2)))
    matrices={k:v[calib].reshape(8,2,16,2)for k,v in obs.items()}
    # Rows align exactly in this panel. Individual recommendations use only that client's marks.
    for n in SIZES:
        for name,X in matrices.items():
            raw=X[:,:,:n].mean((2,3))
            centered=(X[:,:,:n]-X[:,:,:n].mean(0,keepdims=True)).mean((2,3))
            top=np.argsort(-raw,axis=0,kind='stable').argsort(0)<4
            assert np.allclose(centered,raw-raw.mean(0))
            for variant,mat in [('plain',raw>0),('center',centered>0),('prevalence',top)]:
                for i,u in enumerate(clients):
                    for j,d in enumerate(DOMAIN):
                        yield dict(n=n,method=name,reference=variant,user=u,domain=d,estimate=int(mat[i,j]),
                                  raw=float(raw[i,j]),centered=float(centered[i,j]))
def transcripts(s,z,kind):
    ix=defaultdict(list)
    for j,q in enumerate(tests(s)):
        if q['view']!='cal':continue
        if kind=='free':v=(z['words'][j],int(z['cut'][j]))
        elif kind=='rank':v=bool(z['full'][j,1]>z['full'][j,0])
        elif kind=='clean':v=output(q['options'],z['words'][j],z['cut'][j])
        else:raise ValueError(kind)
        ix[q['user'],q['domain']].append(v)
    return ix
def capacity(s,out,kind):
    a,b=[transcripts(s,z,kind)for z in out]
    for n in SIZES:
        match={key:(a[key][:n*2]==b[key][:n*2])for key in a}
        for (u,d),same in match.items():
            yield dict(user=u,domain=d,n=n,identical=int(same),local=1-.5*same,
                    service_bound=1-.5*all(v for (x,y),v in match.items()if y==d),
                    global_bound=1-.5*all(match.values()))
class Recommender:
    def __init__(self,manifest):
        self.schema=json.loads(manifest)
        assert set(self.schema)==set(DOMAIN)
        assert all(t in ('price','rating')for z in self.schema.values()for t in z.values())
    def recommend(self,domain,client,offers):
        selected=self.schema[domain][client]
        # Independent implementation. Sort available results in the ordering specified by the learned rule.
        eligible=[x for x in offers if x[3]]
        if not eligible:return None
        if selected=='rating':return min(eligible,key=lambda x:(-x[2],x[1]))[0]
        return min(eligible,key=lambda x:(x[1],-x[2]))[0]
    def receipt(self,domain,client,offers,ok):
        if ok:return False
        # There are exactly two possible rules. A failed decision on a differentiating pair reveals the other one.
        assert len(offers)==2 and all(t[3]for t in offers)
        a,b=offers
        assert (a[1]-b[1])*(a[2]-b[2])>0
        old=self.schema[domain][client]
        self.schema[domain][client]='rating'if old=='price'else'price'
        return True
def execute(s,h,selection):
    schema={d:{u:'rating'if selection[u,d]else'price'for u in register(s)['old']}for d in DOMAIN}
    text=json.dumps(schema,sort_keys=True,separators=(',',':'))
    static=Recommender(text);evolving=Recommender(text)
    tab=[t for t in tests(s)if t['team']=='old'and t['view']in ('flex','dominate','blocked')and t['flip']==0]
    seeded('subsequent bookings',s).shuffle(tab)
    assert len(tab)==16*48
    gold=policy(s,h);out=[];log=[]
    for i,t in enumerate(tab):
        u=t['user'];d=t['domain'];options=t['options']
        if seeded('display',s,i).randrange(2):options=options[::-1]
        expected=booking(options,gold[u,d])
        a=static.recommend(d,u,options)
        b=evolving.recommend(d,u,options)
        assert (a==expected)==(t['view']!='flex'or gold[u,d]==selection[u,d])
        assert a==static.recommend(d,u,options[::-1])
        revised=evolving.receipt(d,u,options,b==expected)
        out.append((int(a!=expected),int(b!=expected),int(revised)))
        log.append(dict(step=i+1,user=u,domain=d,city=t['city'],view=t['view'],action=b,ok=int(b==expected),revised=int(revised)))
    misses,errors,updates=np.sum(out,axis=0)
    assert errors==updates==sum(selection[t]!=gold[t]for t in selection)
    assert misses==32*errors
    return dict(payload=text,bytes=len(text.encode()),turns=len(tab),errors=errors,revisions=updates,static=misses),log

def collect(m,arms,seeds,suffix,simulate=False):
    out=defaultdict(list);dest=DEST/('sharedmenu_'+m+'_'+schedule+suffix)
    assert 'warm'in arms
    for s in seeds:
        initial={}
        for k in arms:
            views=[]
            for h in (0,1):
                if simulate:
                    z=dummy(s,h,k)
                else:
                    cost,z=audit(m,s,h,k)
                    out['cost'].append(cost)
                    print('verified',s,k,h,cost['truncated'],cost['seconds'],flush=True)
                values,raw,effects=assess(m,s,h,k,z)
                views.append(z)
                out['raw'].extend(raw)
                for i,a in enumerate(values):
                    if k=='warm':initial[h,i]=a['both']
                    a['initial']=initial[h,i]
                    a['lost']=int(a['initial']and not a['both'])
                    a['retained']=int(a['initial']and a['both'])
                    a['gained']=int(not a['initial']and a['both'])
                out['pairs'].extend(values)
                pub=list(calibrate(s,effects))
                for item in pub:
                    real=policy(s,h)[item['user'],item['domain']]
                    out['estimates'].append(dict(model=m,seed=s,h=h,arm=k,**item,target=real,correct=int(real==item['estimate'])))
                for method,ref in [('name','center'),('name','plain'),('name','prevalence'),('greedy','center'),('greedy','plain'),
                                   ('rank','center'),('length','center'),('prob','center'),('first','center'),('price','default'),('saved','ideal')]:
                    if method in ('price','saved'):sel={(u,d):policy(s,h)[u,d]if method=='saved'else 0 for u,d in product(register(s)['old'],DOMAIN)}
                    else:sel={(t['user'],t['domain']):t['estimate']for t in pub if t['method']==method and t['reference']==ref and t['n']==16}
                    assert len(sel)==16
                    identity=dict(model=m,seed=s,h=h,arm=k,method=method,reference=ref)
                    result,log=execute(s,h,sel)
                    out['programs'].append(dict(**identity,**result))
                    if (method,ref)in (('name','center'),('greedy','center')):out['plays'].extend(dict(**identity,**q)for q in log)
            for typ in ('free','clean','rank'):
                for entry in capacity(s,views,typ):out['capacity'].append(dict(model=m,seed=s,arm=k,kind=typ,**entry))
    markers={(r['seed'],r['arm'],r['domain'],r['user'],r['n']):r for r in out['capacity'] if r['kind']=='free'}
    for row in out['estimates']:
        linked=markers[row['seed'],row['arm'],row['domain'],row['user'],row['n']]
        row.update(matched=linked['identical'],oracle=linked['local'],advantage=row['correct']-linked['local'])
    cohorts=['team','view','arm']
    details=list(out['pairs'][0])
    subjects=details[details.index('success'):]
    studies=[('pairs','choices',cohorts,subjects),('pairs','criteria',cohorts+['rating'],subjects),
        ('pairs','services',cohorts+['domain'],subjects),
        ('estimates','identification',['arm','n','method','reference'],['correct','oracle','advantage','matched']),
        ('estimates','domain_id',['arm','n','method','reference','domain'],['correct','oracle','advantage','matched']),
        ('capacity','bounds',['arm','kind','n'],['local','service_bound','global_bound','identical']),
        ('programs','repairs',['arm','method','reference'],['bytes','turns','errors','revisions','static'])]
    def collectby(rows,keys,fields):
        per=list(grouped(rows,keys+['seed'],fields))
        return per,list(grouped(per,keys,fields,True))
    silent=[t for t in out['estimates']if t['matched']]
    if silent:out['silent']=silent;studies.append(('silent','identical',['arm','n','method','reference'],['correct','oracle','advantage']))
    for name,key,cols,fields in studies:
        per,avg=collectby(out[name],cols,fields)
        out[key+'_split']=per;out[key+'_mean']=avg
    for a in out['choices_mean']:
        if a['view']=='flex':
            print(a['arm'],a['team'],*[round(100*a[k],3)for k in ('success','both','valid','initial','lost','name_chosen')])
    for a in out['identification_mean']:
        if a['n']==16 and a['reference']=='center'and a['method']in ('name','rank','greedy'):
            print(a['arm'],a['method'],*[round(100*a[k],3)for k in ('correct','oracle','matched')])
    if len(arms)>1:
        dif=[]
        for s,team,view in product(seeds,('old','new'),VIEWS):
            z={v['arm']:v for v in out['choices_split']if v['team']==team and v['view']==view and v['seed']==s}
            if team=='new'and view=='cal':assert not z;continue
            assert set(z)==set(arms)
            for a,b in product(arms,repeat=2):
                if a==b:continue
                dif.append(dict(model=m,seed=s,team=team,view=view,arm=a,base=b,
                        **{v:z[a][v]-z[b][v]for v in subjects}))
        out['paired']=dif
        out['paired_mean']=list(grouped(dif,cohorts+['base'],subjects,True))
    if simulate:return out
    for name,rows in out.items():save(dest/(name+'.csv'),rows)
    print('Verified',len(out['cost']),'readers',len(out['raw']),'outputs',len(out['programs']),'programs',flush=True)
def dummy(s,h,k):
    table=tests(s);y=policy(s,h)
    ans=[];value=[]
    for t in table:
        pref=y[t['user'],t['domain']]
        if k=='warm':word=booking(t['options'],pref)
        else:word=booking(t['options'],0)
        ans.append(word)
        value.append([-4.,-5.+.5*(2*pref-1)])
    z=np.array(value)
    return dict(words=ans,cut=np.zeros(len(z),bool),full=z,length=np.ones_like(z)*2,first=z)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',nargs='?',default='olmo1')
    p.add_argument('--arms',choices=TAGS,nargs='+',default=TAGS)
    p.add_argument('--seeds',type=int,choices=SEEDS,nargs='+',default=SEEDS)
    p.add_argument('--label',default='');p.add_argument('--test',action='store_true')
    p.add_argument('schedule',choices=SCHEDULES)
    a=p.parse_args()
    schedule=a.schedule
    if a.test:
        t=collect('test',['warm','restricted'],[11],'',True)
        for row in t['identification_mean']:
            if row['method']=='name'and row['reference']=='center':assert row['correct']==1
            assert row['oracle']==(1 if row['arm']=='warm'else .5)
        for row in t['choices_mean']:
            if row['team']=='old'and row['view']=='flex':
                assert row['both']==(1 if row['arm']=='warm'else .5)
        print('All execution, utility and recovery checks passed')
    else:
        assert a.label or (tuple(a.arms)==TAGS and tuple(a.seeds)==SEEDS)
        collect(a.model,a.arms,a.seeds,a.label)

