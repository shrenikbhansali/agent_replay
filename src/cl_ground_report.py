"""Audit and evaluate blind memory selection. Truth enters only the independent reporter."""
from cl_ground import *
from cl_delta_report import save,grouped,DEST
from collections import defaultdict,Counter
import argparse
TRUTH='18abde771052bc29a5d4022c05166e1561e56e393979b5e2c9c7a564765df70e'
PAIRS=[('learn','pretrained'),('learn','shortcut'),('first','learn'),('random','first'),
       ('twice','first'),('fixed','first'),('fixed','guess'),('fixed','twicefixed'),
       ('votes','first'),('joint','first'),('joint','twicejoint'),('joint','guess'),
       ('fixed','votes'),('joint','fixed'),('fixed','replay'),('joint','replay'),
       ('replay','first'),('twicefixed','twice'),('twicejoint','twice'),('guess','first')]
KEYS='direct natural every first first_natural stable empty empty_natural empty_every slot slot_every pooled votes vote_tie pool_tie chance upstream coverage onesource pooled_gain vote_gain natural_gain'.split()
ORACLE='offset strict_offset tied_offset oracle_loss pooled votes direct every slot_every'.split()
def choose(score,key):
    """Canonical test order is randomized *for tie breaking* only."""
    assert score.shape==key.shape and score.shape[1]==4
    best=np.take_along_axis(score,key,1).argmax(1)
    return key[np.arange(len(key)),best]

def measures(raw,bias,lab,sequence,gold,keys):
    n=len(gold);ar=np.arange(n)
    assert raw.shape==bias.shape==lab.shape==sequence.shape==(n,4,4)
    assert gold.shape==keys.shape==(n,4) and np.isin(gold,[0,1]).all()
    for x in (lab,sequence):
        assert np.all(np.sort(x,axis=2)==np.arange(4)) and np.all(np.sort(x,axis=1)==np.arange(4)[None,:,None])
    assert np.all(np.sort(keys)==np.arange(4))
    z=raw.astype(np.float64)
    def select(data):
        a=data.argmax(-1)
        # Convert the chosen letter to the canonical session index on each display.
        return np.take_along_axis(lab.argsort(-1),a[:,:,None],2).squeeze(-1)
    def hit(indices):return np.take_along_axis(gold,indices,1)
    pick=select(z);e=select(z-bias);sl=select(z-z.mean(1,keepdims=True))
    hits=hit(pick);emp=hit(e);slot=hit(sl)
    counts=np.eye(4)[pick].sum(1)
    consensus=np.take_along_axis(z,lab,2).sum(1)
    pool=choose(consensus,keys)
    vote=choose(counts,keys)
    first=(pick==sequence[:,:,0])
    position=np.take_along_axis(sequence.argsort(-1),pick[:,:,None],2).squeeze(-1)
    underlying=gold[ar,sequence[:,0,0]]
    ties=lambda data: ((data==data.max(1,keepdims=True)).sum(1)>1)
    out=dict(direct=hits.mean(1),natural=hits[:,0],every=hits.all(1),
          first=first.mean(1),first_natural=first[:,0],stable=(counts.max(1)==4),
          empty=emp.mean(1),empty_natural=emp[:,0],empty_every=emp.all(1),
          slot=slot.mean(1),slot_every=slot.all(1),pooled=gold[ar,pool],votes=gold[ar,vote],
          vote_tie=ties(counts),pool_tie=ties(consensus),chance=gold.mean(1),
          upstream=underlying,coverage=gold.any(1),onesource=gold.sum(1)==1)
    for k,a in [('pooled_gain','pooled'),('vote_gain','votes'),('natural_gain','natural')]:
        out[k]=out[a]-underlying
    # Compute the unrestricted additive correction bound only with a unique labeled item.
    # A different optimal permutation of equal sum still permits a weak but no strict correction.
    perm=np.array(TUPLES)
    paths=np.stack([z[:,np.arange(4),p].sum(1)for p in perm],axis=1)
    target=lab[ar,:,gold.argmax(1)]
    mask=(perm[None]==target[:,None]).all(-1)
    assert np.all(mask.sum(1)==1)
    alt=np.where(mask,-np.inf,paths).max(1)
    margin=paths[mask]-alt
    out.update(offset=margin>=0,strict_offset=margin>0,tied_offset=margin==0,
               oracle_loss=out['pooled']-(margin>0).astype(int))
    ix=out['onesource']
    assert np.all(out['strict_offset'][ix]<=out['pooled'][ix])
    assert np.all(out['every'][ix]<=out['offset'][ix])
    assert np.all(out['slot_every'][ix]<=out['offset'][ix])
    assert np.all(out['empty_every'][ix]<=out['offset'][ix])
    assert np.array_equal(first,position==0)
    assert sorted(out)==sorted(set(KEYS+ORACLE))
    return {k:v.astype(float)for k,v in out.items()},dict(pick=pick,pool=pool,vote=vote,
                                  position=position,empty=e,slot=sl,margin=margin)

def panel(s,tag):
    data=read(s,tag);n=len(data)//4
    assert np.array_equal([r[2]for r in data],np.repeat(np.arange(n),4))
    assert all(r[1]==-1 for r in data)
    aux=lambda j:np.array([r[j]for r in data]).reshape(n,4,4)
    lab=aux(7);sequence=aux(5);letters=aux(6)
    assert np.array_equal(np.take_along_axis(lab,sequence,axis=2),letters)
    assert np.all(letters==letters[:,:1,:])
    idx=np.array([TUPLES.index(tuple(ls))for ls in letters.reshape(-1,4)]).reshape(n,4)
    if tag=='dolphin':
        assert sha(DIR/'truth.json.gz')==TRUTH
        t=get(DIR/'truth.json.gz')
        assert n==len(t)==600 and np.all(sequence[:,0]==np.arange(4))
        gold=np.array([v['correct']for v in t])
        assert int(gold[:,0].sum())==167 and Counter(gold.sum(1))=={0:296,1:291,2:13}
        person=np.array([v['person']for v in t])
        unique=np.array([v['unique']==4 for v in t])
    else:
        assert tag=='held'
        t=get(path(s,'audit'))['test']['details']
        assert n==len(t)==86
        y=np.array([v['target']for v in t]);assert np.all((y>=0)&(y<4))
        gold=np.eye(4,dtype=int)[y]
        unique=np.array([v['duplicates']==0 for v in t])
        person=np.full(n,'held')
    keys=np.array([roll('206 evaluation ties',s,tag,j).sample(range(4),4)for j in range(n)])
    return idx,lab,sequence,gold,keys,person,unique

def inspect(m,s,k,proof,training):
    path0=locate(m,s,k);d=fetch(path0/'complete.json')
    env=fetch(path0/'environment.json')
    assert env['target']=='full' and env['rank']==8
    assert (m,s,k)==tuple(d[v]for v in ('model','seed','stage'))
    assert d['proof']==sha(CHECK)==sha(path0/'code/proof.json')
    assert all(sha(path0/'code'/p)==h for p,h in fetch(path0/'hashes.json').items())
    assert d['adapter']==sha(path0/'adapter/adapter_model.safetensors') and d['scores']==sha(path0/'outputs.npz')
    if k in PARENT:
        pre=locate(m,s,PARENT[k])
        assert d['parent']==pre.name and d['parent_sha']==sha(pre/'complete.json')
        assert fetch(path0/'hashes.json')==fetch(pre/'hashes.json')
    else:assert 'parent'not in d
    assert d['data']==stream(k)
    a=d['counts']
    with np.load(path0/'outputs.npz',allow_pickle=False)as raw:
        z={t:raw[t]for t in raw.files}
    assert all(np.isfinite(x).all()for x in z.values())
    names={'blank','held','dolphin'}
    spent=0
    for name in names:
        v=proof[name]
        assert d['obs'][name]['fp']==v['fp']and d['obs'][name]['tokens']==v['count']
        assert z[name].shape==(v['n'],4)
        spent+=v['count']
    loss0=loss1=lastnorm=-1.
    target=stream(k)
    if target is not None:
        train=d['train'];p=proof[target]
        assert train['fp']==p['fp'] and train['tokens']==p['count']==a['train']
        assert train['rows']==p['n']==a['steps']*8 and 0<=d['check']<.2
        assert z['curve'].shape==(a['steps'],2)
        names.add('curve')
        loss0=z['curve'][:24,0].mean();loss1=z['curve'][-24:,0].mean();lastnorm=z['curve'][-24:,1].mean()
        kind=k.removeprefix('twice')
        if target=='practice' and kind!='joint':
            ix=np.array([r[2]for r in training]);labels=np.array([r[7]for r in training])
            if kind=='guess':
                expected=np.array([roll('206 blind',s,i).randrange(4)for i in range(96)])
            else:
                assert kind in ('fixed','votes') and z['before'].shape==(768,4)
                names.add('before');spent+=p['count']
                initial=z['before'].astype(float)
                values=initial if kind=='fixed'else np.eye(4)[initial.argmax(-1)]
                same=np.take_along_axis(values,labels,1)
                expected=np.array([same[ix==j].sum(0).argmax()for j in range(96)])
            names.update(['targets','win'])
            assert np.array_equal(expected,z['win'])
            assert np.array_equal(labels[np.arange(len(ix)),expected[ix]],z['targets'])
            assert np.all(np.bincount(z['targets'])==192)
        assert 0<a['eval']-spent<=p['max']
    else:
        assert a['eval']==spent and a['train']==a['steps']==0
    assert set(z)==names
    cost=dict(model=m,seed=s,stage=k,run=path0.name,dev=env['gpu'],seconds=d['elapsed'],prep_s=d.get('pre_s',0.),
            train_s=d['train_s'],eval_s=d['eval_s'],peak=d['peak_mib'],start_loss=loss0,end_loss=loss1,
            end_norm=lastnorm,**a)
    return z,cost

def rows_of(info,x,where,columns):
    n=int(where.sum())
    assert n
    return dict(**info,n=n,**{name:float(x[name][where].mean())for name in columns})
def report(m,seeds,stages,label):
    root=DEST/('ground_'+m+label)
    root.mkdir(exist_ok=True,parents=True)
    logs=defaultdict(list);vectors={}
    for s in seeds:
        tasks={a:panel(s,a)for a in ('dolphin','held')}
        proof=fetch(CHECK)[str(s)]
        for a in proof:assert sha(path(s,a))==proof[a]['sha']
        blank=read(s,'blank')
        assert [tuple(x[6])for x in blank]==TUPLES
        training=read(s,'practice')
        for k in stages:
            z,charge=inspect(m,s,k,proof,training)
            logs['cost'].append(charge)
            for tag,(idx,lab,ordr,gold,keys,person,unique)in tasks.items():
                raw=z[tag].reshape(-1,4,4)
                h=z['blank'][idx]
                values,latent=measures(raw,h,lab,ordr,gold,keys)
                info=dict(model=m,seed=s,stage=k,task=tag)
                for term,v in latent.items():vectors[f'{s}_{k}_{tag}_{term}']=v
                subs={'all':np.ones(len(gold),bool),'distinct':unique,'covered':gold.any(1),'single':gold.sum(1)==1}
                if tag=='dolphin':subs.update({n:person==n for n in sorted(set(person))})
                for g,mask in subs.items():
                    logs['scores'].append(rows_of(dict(**info,subset=g),values,mask,KEYS))
                    one=mask&(gold.sum(1)==1)
                    logs['oracle'].append(rows_of(dict(**info,subset=g),values,one,ORACLE))
                for j in range(len(gold)):
                    val={name:values[name][j]for name in KEYS}
                    logs['items'].append(dict(**info,idx=j,persona=person[j],distinct=int(unique[j]),**val))
            print('checked',m,s,k,round(charge['seconds'],1),flush=True)
    for key,cols in [('scores',KEYS),('oracle',ORACLE)]:
        logs[key+'_mean']=list(grouped(logs[key],['model','stage','task','subset'],['n',*cols],True))
        pairs=defaultdict(dict)
        for row in logs[key]:pairs[(row['model'],row['seed'],row['task'],row['subset'])][row['stage']]=row
        for (model,seed,tag,g),pairs0 in pairs.items():
            for a,b in PAIRS:
                if a in pairs0 and b in pairs0:
                    assert pairs0[a]['n']==pairs0[b]['n']
                    logs[key+'_pair'].append(dict(model=model,seed=seed,task=tag,subset=g,arm=a,base=b,
                                           **{t:pairs0[a][t]-pairs0[b][t]for t in cols}))
        if logs[key+'_pair']:
            logs[key+'_effects']=list(grouped(logs[key+'_pair'],['model','task','subset','arm','base'],cols,True))
    for key,values in logs.items():
        if values:save(root/(key+'.csv'),values)
    np.savez_compressed(root/'traces.npz',**vectors)
    for row in logs['scores_mean']:
        if row['subset']=='all':
            print(row['task'],row['stage'],*[round(100*row[q],2)for q in 'direct natural every first empty slot pooled votes'.split()])
    print('verified',m,len(logs['cost']),len(logs['items']),sha(root/'traces.npz'),flush=True)

def check():
    """Independent constructed checks for display scoring and the oracle on real layouts."""
    for s in SEEDS:
        for tag in ('held','dolphin'):
            idx,lab,seq,gold,keys,person,distinct=panel(s,tag)
            n=len(idx);a=np.arange(n)
            q=gold.argmax(-1)
            true=lab[a,:,q]
            raw=np.eye(4)[true]*4.
            high=lab[a[:,None],np.arange(4),seq[:,:,0]]
            nuisance=np.eye(4)[high]*11.
            out,tr=measures(raw+nuisance,nuisance,lab,seq,gold,keys)
            assert np.array_equal(out['direct'],gold.mean(1))and np.all(out['first']==1)
            assert np.array_equal(out['natural'],out['upstream'])
            assert np.all(out['vote_tie']==1) and np.all(tr['vote']==keys[:,0])
            for name in ['pooled','slot','empty']:
                assert np.array_equal(out[name],gold.any(1))
            assert np.all(out['strict_offset'][gold.sum(1)==1]==1)
            zero,_=measures(nuisance,nuisance,lab,seq,gold,keys)
            assert np.all(zero['tied_offset']==1)
            rng=np.random.RandomState(s)
            x=rng.normal(size=raw.shape)
            fixed,_=measures(x,nuisance,lab,seq,gold,keys)
            shifted,_=measures(x+nuisance,nuisance,lab,seq,gold,keys)
            for name in ('slot','pooled','strict_offset','offset','slot_every'):
                assert np.array_equal(fixed[name],shifted[name])
            for j in range(min(30,len(idx))):
                all_scores=[sum(x[j,t,u]for t,u in enumerate(p))for p in permutations(range(4))]
                assert (np.argmax(all_scores)==TUPLES.index(tuple(true[j])))==bool(fixed['strict_offset'][j])
                for t in range(4):
                    picked=lab[j,t].tolist().index(x[j,t].argmax())
                    assert seq[j,t].tolist().index(picked)in range(4)
    print('verified score invariants and independent oracle with six panels',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['olmo1','olmo7','check'])
    p.add_argument('--label',default='')
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    p.add_argument('--stages',choices=STAGES,nargs='+',default=STAGES)
    a=p.parse_args()
    assert a.label or (tuple(a.seeds)==SEEDS and tuple(a.stages)==STAGES)
    check()
    if a.model!='check':report(a.model,a.seeds,a.stages,a.label)

