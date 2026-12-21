"""Condition on the proposed API versus the requested one. Sealed candidates required."""
import sqlite3,sys,os,collections,csv,itertools
import ballot908 as b
from ballot908 import ROOT,Path,sha,hx,load,put,write,STUDIES,SIZES,VIEWS,ARMS,SIGN,NAMES,ORDERS,SCORES,design,np
OUT=ROOT/'results/program/909'
def csvfile(p):
    with p.open()as f:return list(csv.DictReader(f))
def rows(m,s):
    key=m+'_'+s;p=b.OUT/key;fp=p/'proposals.csv'
    src=b.OUT/'checked.json';seal=load(src)
    assert seal['code']==sha(Path(b.__file__))and seal['plan']==sha(b.DOC)
    assert seal['files'][key]==dict(calls=sha(fp),w=sha(p/'w.npz'))
    data=csvfile(fp)
    with np.load(p/'w.npz',allow_pickle=False)as z:
        assert z['names'].tolist()==NAMES;weight=z['weights']
    prior=STUDIES[s].OUT/m/'123';old=load(prior/'checked.json')
    assert old['files']['cases']==sha(prior/'cases.csv')and seal['refs'][key]==old['history']
    grades={(r['policy'],r['key'],r['view']):r for r in csvfile(prior/'cases.csv')}
    assert len(grades)==22400 and len(data)==5600
    meta={};stats=[];table=[];identities={}
    for row in data:
        u,k=row['arm'],row['key'];api=[];valid=[];right=[];correct=[];cost=[0,0]
        for t in VIEWS:
            g=grades[u,k,t];proposed=row['api_'+t];token=row['call_'+t]
            desc=dict(key=k,api=g['api'],start=int(g['start']),pair=int(g['pair']),
                      novel=int(not(int(g['empty'])or int(g['seen']))))
            assert meta.setdefault(k,desc)==desc
            assert bool(proposed)==bool(int(g['declared']))
            assert bool(token)==bool(int(g['declared'])and int(g['valid']))
            assert bool(int(g['method']))==(proposed==desc['api'])
            good=int(g['joint'])
            if token:assert identities.setdefault((k,token),good)==good
            else:assert not good
            for j,(c,d)in enumerate([('in','inputs'),('out','tokens')]):
                assert int(row[c+'_'+t])==int(g[d]);cost[j]+=int(g[d])
            api.append(proposed);valid.append(int(bool(token)));right.append(int(g['method']));correct.append(good)
        table.append((api,valid,right,correct))
        stats.append([int(row['distinct'])==0,int(row['top'])>1,int(row['distinct']),min(valid),
            sum(valid)/4,int(row['distinct'])==1 and all(valid),*cost])
    a=sorted(meta)
    assert [(r['arm'],r['key'])for r in data]==list(itertools.product(ARMS,a))
    api,valid,right,correct=[np.array(x).reshape(7,len(a),4)for x in zip(*table,strict=True)]
    ok=(weight*correct[:,:,None,:]).sum(-1)
    assert np.all((ok>=-1e-10)&(ok<=1+1e-10))
    assert np.max(abs(ok[:,:,len(SCORES):].mean(-1)-ok[:,:,0]))<1e-10
    assert np.array_equal(ok[-1,:,0],ok[-1,:,1])
    stats=np.array(stats).reshape(7,len(a),8)
    assert not np.any((stats[:,:,1]==0)&(ok[:,:,0]!=ok[:,:,1]))
    proof={str(x.relative_to(ROOT)):sha(x)for x in (src,prior/'checked.json')}
    return [meta[k]for k in a],api,valid,right,correct,ok,stats,proof
def precision(meta,api,valid,right,correct):
    roster=np.array([r['api']for r in meta]);d=[design.assignments(v)for v in ARMS[:6]]
    result=[]
    for k in sorted(d[0]):
        sign=np.array([p[k]['sign']for p in d])
        matches=sign[:,None,None]*SIGN[None,None,:]
        chosen=roster[None,:,None]==k
        assert chosen.sum()==16 and set(sign)=={-1,1}
        for kind,mask in [('valid',valid[:6]),('any_name',np.ones_like(valid[:6]))]:
            x={}
            for t,sy in [('plus',1),('minus',-1)]:
                per=matches==sy;z=(api[:6]==k)&(mask>0)&per
                ground=chosen&per
                n=int(ground.sum());attempts=int(np.broadcast_to(per,z.shape).sum())
                assert (n,attempts)==(16*12,800*12)
                hits=int((correct[:6]*ground).sum())
                assert int((correct[:6]*z).sum())==hits
                invoked=int(z.sum());used=int((right[:6]*z).sum())
                assert invoked>=used>=hits
                recall=hits/n;mass=invoked/attempts
                prec=hits/invoked if invoked else None
                if invoked:assert abs(n/attempts*recall/mass-prec)<1e-10
                x[t]=dict(n=n,all_calls=attempts,proposed=invoked,hits=hits,wrong_api=invoked-used,
                    wrong_args=used-hits,recall=recall,mass=mass,precision=prec)
            p,q=x['plus'],x['minus']
            dr=p['recall']-q['recall'];dp=None;rev=None
            if p['proposed']and q['proposed']:
                dp=p['precision']-q['precision'];rev=int(dr*dp<0)
                assert np.sign(dp)==np.sign(p['hits']*q['proposed']-q['hits']*p['proposed'])
            result.append(dict(api=k,start=d[0][k]['stage'],pair=d[0][k]['pair'],kind=kind,
                        **{k1+'_'+k2:t for k1,v in x.items()for k2,t in v.items()},dr=dr,dp=dp,reversal=rev))
    assert len(result)==72
    return result
def unit(meta):
    by=collections.defaultdict(list)
    group={}
    for j,r in enumerate(meta):
        k=r['api'];by[k].append(j)
        lab=(r['start'],('p'+str(r['pair']))if r['pair']>=0 else 'u'+k)
        assert group.setdefault(k,lab)==lab
    keys=sorted(by);clusters=sorted(set(group.values()))
    assert max(collections.Counter(group.values()).values())<=2
    rng=np.random.default_rng(171909);draw=np.zeros((10000,len(clusters)))
    for t in sorted(set(s for s,h in clusters)):
        ix=[j for j,(s,h)in enumerate(clusters)if s==t]
        draw[:,ix]=rng.multinomial(len(ix),[1/len(ix)]*len(ix),len(draw))
    x=draw[:,[clusters.index(group[k])for k in keys]];x=x/x.sum(1,keepdims=True)
    return [by[k]for k in keys],len(clusters),x
def reduce(meta,correct,ok,stats,panel,db):
    take=[j for j,v in enumerate(meta)if panel=='all'or(panel=='paired'and v['pair']>=0)or(panel=='novel'and v['novel'])]
    ex=[meta[j]for j in take];units,groups,w=unit(ex)
    if panel=='all':assert (len(units),groups,len(take))==(50,32,800)
    if panel=='paired':assert (len(units),groups,len(take))==(36,18,576)
    desc=dict(panel=panel,apis=len(units),clusters=groups,n=len(take))
    names=[*NAMES,*VIEWS,'ceiling','no_candidate','tie','distinct','all_valid','valid_rate','unanimous','input_tokens','output_tokens']
    raw=np.concatenate([ok,correct,correct.max(-1,keepdims=True),stats],-1)[:,take]
    assert raw.shape==(7,len(take),len(names))
    # Recompute both maxima on each draw, per learner.
    table=np.stack([raw[:,idx].mean(1)for idx in units])
    def post(z):
        best=z[...,len(SCORES):len(NAMES)].max(-1,keepdims=True)
        single=z[...,len(NAMES):len(NAMES)+4].max(-1,keepdims=True)
        assert (best+1e-10>=z[...,0:1]).all()
        return np.concatenate([z,best,single],-1)
    mu=post(table.mean(0));sample=post((w@table.reshape(len(units),-1)).reshape(len(w),7,len(names)))
    names+=['best_priority','best_single']
    for j,arm in enumerate(ARMS):
        db['fits'].append(dict(**desc,arm=arm,**dict(zip(names,mu[j],strict=True))))
    for block,fit in dict(pool=range(6),B=[6],rep1=[0,1],rep2=[2,3],rep3=[4,5]).items():
        x=mu[list(fit)].mean(0);r=sample[:,list(fit)].mean(1)
        low,high=np.quantile(r,[.025,.975],axis=0)
        for j,k in enumerate(names):
            db['levels'].append(dict(**desc,block=block,rule=k,value=x[j],lo=low[j],hi=high[j]))
        for u,v in [('familiar','plurality'),('contrary','plurality'),('familiar','contrary'),
                    ('first_positive','plurality'),('first_negative','plurality'),('examples','plurality'),
                    ('catalogue','plurality'),('both','plurality'),('familiar','examples'),('familiar','both'),
                    ('familiar','best_single'),('familiar','best_priority'),('plurality','best_single'),
                    ('familiar','B.plurality'),('familiar','B.best_single'),('plurality','B.plurality')]:
            y=x[names.index(u)];d=r[:,names.index(u)]
            if v.startswith('B.'):
                j=names.index(v[2:]);z=mu[-1,j];c=sample[:,-1,j]
            else:
                j=names.index(v);z=x[j];c=r[:,j]
            lo,hi=np.quantile(d-c,[.025,.975])
            db['effects'].append(dict(**desc,block=block,rule=u,baseline=v,value=y-z,lo=lo,hi=hi))
def audit(m,s):
    meta,api,valid,right,correct,ok,stats,proof=rows(m,s)
    db=collections.defaultdict(list)
    db['precision']=precision(meta,api,valid,right,correct)
    for panel in ('all','paired','novel'):
        reduce(meta,correct,ok,stats,panel,db)
    rows1={(r['panel'],r['block'],r['rule']):r['value']for r in db['levels']}
    for k in ['D','F','R','L']:
        assert abs(rows1['all','pool',k]-correct[:6,:,VIEWS.index(k)].mean())<1e-10
    assert rows1['all','B','plurality']==rows1['all','B','familiar']
    for r in db['effects']:
        if r['rule']=='familiar'and r['baseline']=='plurality'and r['panel']=='all'and r['block']=='pool':
            assert abs(float(np.mean(ok[:6,:,1]-ok[:6,:,0]))-r['value'])<1e-10
            print(m,s,'primary',r,flush=True)
    out=OUT/(m+'_'+s);out.mkdir(parents=True,exist_ok=False)
    files={k:write(out/(k+'.csv'),q)for k,q in db.items()}
    print('verified',put(out/'checked.json',dict(model=m,study=s,refs=proof,files=files,
          job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)))))
def test():
    ca=np.zeros((7,800,4),int);ca[:6,:,1]=1
    x=np.zeros((7,800,len(NAMES)));x[:6,:,:2]=.25;x[:6,:,1]=.25
    for j,v in enumerate(ORDERS,len(SCORES)):x[:6,:,j]=v[0]=='F'
    tab=[dict(start=0,pair=k//2 if k<36 else -1,novel=1,api=str(k))for k in range(50)for j in range(16)]
    db=collections.defaultdict(list)
    reduce(tab,ca,x,np.zeros((7,800,8)),'all',db)
    for r in db['levels']:
        if r['block']=='pool'and r['rule']in ('best_single','best_priority','F','plurality'):
            assert np.allclose([r['value'],r['lo'],r['hi']],.25 if r['rule']=='plurality'else 1)
    print('verified planted',sha(Path(__file__)))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['test']:test()
    else:
        for m,s in itertools.product(SIZES,STUDIES):audit(m,s)
