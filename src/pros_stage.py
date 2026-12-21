"""Grade frozen, staggered calls, enforce disjointness and serialize analysis before verification."""
from stats_io import *
from pros_paths import *
import square
import gzip
import argparse
from datetime import datetime,timezone


def stamp():
    return datetime.now(timezone.utc).isoformat()


def create_json(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
    print(path.name,digest(path))


def safe_npz(path,d):
    with path.open('xb') as f:np.savez(f,**d)


def cohort():
    first=load(DEST/'first.json')
    assert digest(DEST/'cohort.npz')==first['files']['cohort.npz']
    assert digest(ROOT/'notes/52_prospective.md')==first['protocol']
    with np.load(DEST/'cohort.npz') as z:
        main=dict(z)
    path=DEST/'keys.jsonl.gz'
    assert digest(path)==load(DEST/'prepared.json')[path.name]
    with gzip.open(path,'rt') as f:
        records=[json.loads(s) for s in f]
    label={u['uid']:u['gold'] for u in records}
    assert len(records)==len(label)
    y=np.array([label[u] for u in main['uid']],dtype=np.int8)
    assert np.all((y>=0)&(y<main['nopt']))
    return main,y


def load_stage(stage,main,y):
    target,link=assets(stage)
    sig=digest(link)
    commit=load(link)
    assert commit['stage']==stage and commit['files'][target.name]==digest(target)
    result={};checks=[]
    with np.load(target) as h:wants=dict(h)
    n=len(y)
    for k,pair in FAMILIES.items():
        log=np.full(n,-1,dtype=np.int8)
        for j,name in enumerate(pair):
            run,=[p.parent for p in RUNS.glob(f'pros_{stage}_{name}_*/done.json')]
            args=load(run/'args.json');env=load(run/'environment.json')
            assert args==dict(stage=stage,model=name,request=sig)
            assert env['request_sha']==sig and env['model']==load(ROOT/'env'/f'{name}.json')
            assert env['family']==k and env['side']==j and env['stage']==stage
            done=load(run/'done.json')
            pred=run/'pred.npz'
            assert done['sha256']==digest(pred) and done['replay_max']==0
            with np.load(pred) as z:
                idx=z['idx']
                assert np.array_equal(wants[name],idx) and np.array_equal(idx,np.unique(idx))
                assert (main[k][idx]==(j if stage=='first' else 1-j)).all()
                assert len(idx)==done['n']
                logits=z['logits']
                assert np.isfinite(logits).all() and len(logits)==len(idx)
                scores=np.where(np.arange(5)[None,:]<main['nopt'][idx,None],logits,-np.inf)
                assert np.all(np.argmax(scores,1)==z['pred'])
                assert (log[idx]==-1).all()
                log[idx]=(z['pred']!=y[idx]).astype(np.int8)
            checks.append(dict(stage=stage,request=sig,family=k,model=name,side=j,path=run.name,gpu=env['gpu'],**done))
        result[k]=log
    return result,checks


def protocol_files():
    lines=(ROOT/'notes/52_prospective.md').read_text().splitlines()
    expected={v.split()[1]:v.split()[0] for v in lines if v.startswith(tuple('0123456789abcdef')) and len(v.split())==2 and len(v.split()[0])==64}
    assert len(expected)==12,len(expected)
    for key,val in expected.items():assert digest(ROOT/key)==val
    return expected


def cells(main,first):
    """Only symbols and precommitted seeds. No truth file or paired evidence."""
    lib=square.Library(2,'reg')
    for j,fam in enumerate(FAMILIES):
        assert np.isin(first[fam],[0,1]).all()
        for i,task in enumerate(SPLITS):
            idx=np.where(main['task']==task)[0]
            rng=np.random.default_rng([SEED,j,i,19283])
            obs=2*main[fam][idx]+first[fam][idx]
            n=len(idx);B=n*2//100
            req=square.plan(obs,B,rng,lib)
            sel=np.sort(np.concatenate([r.order for r in req]))
            assert np.array_equal(sel,np.unique(sel)) and len(sel)==B
            d=dict(family=fam,split=task,n=n,B=B)
            for pre,arr in [('observed',obs),('selected',obs[sel])]:
                d.update({f'{pre}_{i}':int(v) for i,v in enumerate(np.bincount(arr,minlength=4))})
            yield d,idx,req,sel


def save_stage(stage,main,labels,checks,extras):
    path,link=assets(stage)
    wants={}
    for k,pair in FAMILIES.items():
        for j,name in enumerate(pair):
            wants[name]=np.flatnonzero(labels[k]&(main[k]!=j))
    safe_npz(path,wants)
    first=digest(DEST/'first.json')
    create_json(link,dict(stage=stage,time=stamp(),first=first,files={path.name:digest(path)},
                runs=checks,analysis=extras,source=digest(Path(__file__))))


def freeze_reviews():
    assert not list(RUNS.glob('pros_review_*/done.json')) and not list(RUNS.glob('pros_remainder_*/done.json'))
    main,y=cohort()
    first,checks=load_stage('first',main,y)
    plans=protocol_files()
    path=DEST/'first_bits.npz'
    safe_npz(path,first)
    chosen={k:np.zeros(len(y),dtype=bool) for k in FAMILIES}
    logs=[];displays={}
    for d,idx,req,sel in cells(main,first):
        chosen[d['family']][idx[sel]]=True
        logs.append(d)
        key=d['family']+'_'+d['split']
        for j,r in enumerate(req):
            for a in ['ix','first','order','d','fallback']:displays[f'{key}_{j}_{a}']=getattr(r,a)
    print('requests',[(k,int(v.sum())) for k,v in chosen.items()])
    snap=DEST/'plan.npz'
    safe_npz(snap,displays)
    write('pros_requests.csv',logs)
    extras=dict(first_bits=digest(path),plan=digest(snap),counts=digest(RES/'pros_requests.csv'),protocol=plans)
    save_stage('review',main,chosen,checks,extras)


def estimate(main,first,review):
    meta=load(DEST/'review.json')['analysis']
    assert meta['protocol']==protocol_files() and digest(DEST/'plan.npz')==meta['plan']
    assert digest(DEST/'first_bits.npz')==meta['first_bits']
    with np.load(DEST/'first_bits.npz') as z:
        for k in FAMILIES:assert np.array_equal(first[k],z[k])
    received={k:np.zeros(len(main['task']),dtype=bool) for k in FAMILIES}
    rows=[]
    with np.load(DEST/'plan.npz') as snap:
        for d,idx,req,sel in cells(main,first):
            fam=d['family'];task=d['split']
            for j,r in enumerate(req):
                for a in ['ix','first','order','d','fallback']:
                    assert np.array_equal(snap[f'{fam}_{task}_{j}_{a}'],getattr(r,a))
            alt=review[fam][idx[sel]]
            assert np.isin(alt,[0,1]).all()
            received[fam][idx[sel]]=True
            answer=dict(zip(sel,alt))
            v=square.estimate(req,answer)
            rows.append(dict(family=fam,split=task,n=d['n'],B=d['B'],**{k:float(a) for k,a in zip(square.OBJ,v)}))
    for k in FAMILIES:assert np.array_equal(received[k],review[k]>=0)
    return rows


def freeze_estimates():
    assert not list(RUNS.glob('pros_remainder_*'))
    main,y=cohort()
    first,check1=load_stage('first',main,y)
    second,checks=load_stage('review',main,y)
    rows=estimate(main,first,second)
    path=DEST/'prior_to_validation.json'
    create_json(path,dict(time=stamp(),results=rows,requests=digest(DEST/'review.json'),evidence=checks,
             source=digest(Path(__file__))))
    write('pros_estimates.csv',rows)
    print('estimated',len(rows),'regressions',*(round(100*r['regression'],2) for r in rows))
    save_stage('remainder',main,{k:second[k]<0 for k in FAMILIES},checks,
           dict(estimates=digest(path),table=digest(RES/'pros_estimates.csv'),review=digest(DEST/'review.json')))


def validate():
    main,y=cohort()
    first,c1=load_stage('first',main,y)
    review,c2=load_stage('review',main,y)
    other,c3=load_stage('remainder',main,y)
    meta=load(DEST/'remainder.json')['analysis']
    prior=DEST/'prior_to_validation.json'
    assert digest(prior)==meta['estimates'] and digest(RES/'pros_estimates.csv')==meta['table']
    assert digest(DEST/'review.json')==meta['review']
    assert load(prior)['results']==estimate(main,first,review)
    rows=[];pairs={}
    for k in FAMILIES:
        assert np.all((review[k]<0)^(other[k]<0))
        alt=np.maximum(review[k],other[k])
        pair=np.stack([first[k],alt],axis=-1)
        rev=main[k]==1
        pair[rev]=pair[rev,::-1]
        assert np.isin(pair,[0,1]).all()
        pairs[k]=pair
    for r in load(prior)['results']:
        fam=r['family'];t=r['split'];idx=main['task']==t
        p=pairs[fam][idx].astype(int)
        counts=np.bincount(2*p[:,0]+p[:,1],minlength=4)
        assert len(p)==r['n'] and np.sum(review[fam][idx]>=0)==r['B']
        info=dict(family=fam,split=t,n=r['n'],B=r['B'],**dict(zip(('n00','n01','n10','n11'),counts)))
        truth=counts@square.SCORE/len(p)
        for k,a in zip(square.OBJ,truth):
            rows.append(dict(**info,task=k,actual=a,estimate=r[k],error=r[k]-a,sq_error=(r[k]-a)**2))
        print(fam,t,'n',len(p),'B',r['B'],'counts',*counts,'regression actual, estimate pp',round(100*truth[0],3),round(100*r['regression'],3))
    write('pros_realized.csv',rows)
    write('pros_compute.csv',c1+c2+c3)
    for k in square.OBJ:
        vals=[r['sq_error'] for r in rows if r['task']==k]
        print(k,'RMS one draw per cell pp',100*np.sqrt(np.mean(vals)))
    np.savez_compressed(DEST/'validated.npz',**pairs,task=main['task'],uid=main['uid'])
    print('validated',digest(DEST/'validated.npz'))


if __name__=='__main__':
    command={'request':freeze_reviews,'estimate':freeze_estimates,'validate':validate}
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=list(command))
    command[p.parse_args().stage]()
