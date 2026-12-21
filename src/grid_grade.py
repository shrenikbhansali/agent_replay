"""Notes 47 and 50. Check blind shards, reconstruct exact uniform-order distributions."""
from stats_io import *
import grid_paths as gp
import qa_grade as qa
import qa_data as data
import gzip
import pandas as pd
import argparse

OUT=gp.GRID/'analysis.npz'
FORMATS=['original','prefill']
def ready(name,part):
    matches=[p.parent for p in RUNS.glob(f'grid_{name}_{part}_*/done.json')]
    assert len(matches)==1,(name,part,matches)
    return matches[0]


def assemble(name,manifest,g,compute):
    root=g['root']
    P=len(root)
    logits=np.full((P,2,5),np.nan,dtype=np.float32)
    full=np.full((P,2),-1,dtype=np.int32)
    mass=np.full((P,2),np.nan,dtype=np.float32)
    shards=gp.shards(name)
    for h in range(shards):
        r=ready(name,h)
        args=load(r/'args.json')
        env=load(r/'environment.json')
        done=load(r/'done.json')
        assert args==dict(model=name,part=h)
        assert env['model']==load(ROOT/'env'/f'{name}.json')
        assert env['input']==manifest and env['offset']==h and env['stride']==shards
        assert env['tokens']==g['letters'].tolist() and env['prefix']==g['prefix'].tolist()
        assert done['sha256']==digest(r/'pred.npz') and done['replay_max']==0
        with np.load(r/'pred.npz') as z:
            idx=z['ix']
            assert np.array_equal(idx,np.arange(h,P,shards))
            assert len(idx)==done['included'] and g['lengths'][idx].sum()==done['tokens']
            logits[idx]=z['logits'];full[idx]=z['full_top'];mass[idx]=z['log_valid']
        compute.append(dict(name=name,part=h,path=r.name,gpu=env['gpu'],**done))
    assert np.isfinite(logits).all() and (full>=0).all() and np.isfinite(mass).all() and mass.max()<1e-4
    return logits,full,mass


def projection(g,z):
    perm=g['perm']
    allowed=perm>=0
    n=allowed.sum(1)
    assert np.all(n==z['nopt'][g['root']])
    starts=np.flatnonzero(np.r_[True,np.diff(g['root'])!=0])
    assert np.array_equal(g['root'][starts],np.arange(len(z['uid'])))
    counts=np.diff(np.r_[starts,len(perm)])
    assert np.array_equal(counts,np.array([0,1,2,6,24,120])[z['nopt']])
    ix=np.where(allowed,np.arange(5),-1)
    assert np.array_equal(np.sort(perm),np.sort(ix))
    assert (ix[starts]==perm[starts]).all()
    # Each group is complete by cardinality and uniqueness of its base-6 encodings.
    codes=6**5*g['root'].astype(np.int64)+(perm+1)@(6**np.arange(5))
    rank=np.argsort(codes)
    assert np.all(np.diff(codes[rank])>0)
    checks=load(data.DEST/'hashes.json')
    assert digest(data.DEST/'shuffle.jsonl.gz')==checks['shuffle.jsonl.gz']
    shuffle=list(data.records('shuffle.jsonl.gz'))
    assert np.array_equal(g['uid'],[p['uid'] for p in shuffle])
    got=np.array([sum((v+1)*6**j for j,v in enumerate(p['perm'])) for p in shuffle])+6**5*np.arange(len(starts))
    other=rank[np.searchsorted(codes[rank],got)]
    assert np.array_equal(codes[other],got)
    assert np.array_equal(starts==other,z['fixed'])
    return starts,other,counts


def verify(name,g,z,red,rank,chosen,matches):
    j,a=divmod(gp.NAMES.index(name),3)
    out=[]
    for i,order in enumerate(data.ORDERS):
        folder,=[p.parent for p in RUNS.glob(f'qa_{name}_{order}_*/done.json')]
        src=folder/'predictions.jsonl.gz'
        assert load(folder/'done.json')['sha256']==digest(src)
        ids=matches[i]
        v=g['perm'][ids]
        allowed=v>=0
        raw=np.full_like(v,np.nan,dtype=np.float32)
        with gzip.open(src,'rt') as f:
            for k,line in enumerate(f):
                row=json.loads(line)
                assert row['uid']==g['uid'][k] and row['perm']==v[k,allowed[k]].tolist()
                raw[k,:len(row['logits'])]=row['logits']
        assert len(ids)==k+1
        original=raw[np.arange(len(v))[:,None],v]
        diffs=np.where(allowed,abs(red[ids]-original),0.)
        assert np.isfinite(diffs).all()
        ch=chosen[ids]!=z['chosen'][j,i,a]
        rk=rank[ids]!=z['rank'][j,i,a]
        wrong=(rank[ids]==0)!=(z['rank'][j,i,a]==0)
        out.append(dict(name=name,order=order,n=len(ids),prior_run=folder.name,changed_top=ch.sum(),
                  changed_rank=rk.sum(),changed_correct=wrong.sum(),max=float(diffs.max()),
                  mean=float(diffs[allowed].mean()),over_1e4=int(np.sum(diffs>1e-4))))
    return out


def collect():
    manifest=load(gp.GRID/'manifest.json')
    for k,v in manifest['files'].items():assert digest(gp.GRID/k)==v
    with np.load(gp.GRID/'meta.npz') as meta:g=dict(meta)
    with np.load(qa.CACHE) as d:z=dict(d)
    assert (g['uid']==z['uid']).all() and z['valid'].all()
    keys=list(data.records('keys.jsonl.gz'))
    assert digest(data.DEST/'keys.jsonl.gz')==load(data.DEST/'hashes.json')['keys.jsonl.gz']
    assert np.array_equal(z['uid'],[p['uid'] for p in keys]) and np.array_equal(z['gold'],[p['gold'] for p in keys])
    starts,other,counts=projection(g,z)
    perm=g['perm'];root=g['root']
    P=len(root);idx=np.arange(P)[:,None]
    arrays=[[] for _ in range(8)]
    compute=[];compare=[]
    for name in gp.NAMES:
        logits,full,mass=assemble(name,manifest,g,compute)
        masked=np.where(perm[:,None,:]>=0,logits,-np.inf)
        order=np.argsort(-masked,axis=-1,kind='stable')
        sorted_values=np.take_along_axis(masked,order,axis=-1)
        margin=sorted_values[:,:,0]-sorted_values[:,:,1]
        best=order[:,:,0]
        ranked=perm[np.arange(P)[:,None,None],order]
        pred=ranked[:,:,0]
        gold=(ranked==z['gold'][root,None,None])
        assert np.all(gold.sum(-1)==1) and np.all(pred>=0)
        rank=gold.argmax(-1)
        letter=g['letters'][np.arange(2),best]
        top_valid=((full[:,:,None]==g['letters'][None])&(perm[:,None]>=0)).any(-1)
        mismatch=(letter!=full)&top_valid
        maxread=max(float(r['vs_full_max']) for r in compute if r['name']==name)
        assert np.all(~mismatch|(margin<=2*maxread+1e-7))
        cmp=verify(name,g,z,logits[:,0,:],rank[:,0],pred[:,0],(starts,other))
        compare.extend(cmp)
        print(name,cmp,'ties',(margin==0).sum(0),'near tie',(margin<=2*maxread).sum(0),'mismatch',mismatch.sum(0))
        for d,a in zip(arrays,[pred.astype(np.int8),best.astype(np.int8),rank.astype(np.int8),margin,mass,full,top_valid,mismatch]):
            d.append(a.T)
    write('grid_compute.csv',compute)
    write('grid_compare.csv',compare)
    out={key:np.stack(x) for key,x in zip(('pred','best','rank','margin','mass','full','valid_top','mismatch'),arrays)}
    np.savez_compressed(OUT,**out,root=root,start=starts,second=other,counts=counts,
         uid=g['uid'],nopt=z['nopt'],gold=z['gold'],flag=g['flag'],task=z['task'],models=gp.NAMES,formats=FORMATS)
    print('checksum',digest(OUT))


def metrics(z):
    starts=z['start'];counts=z['counts']
    assert np.all(np.diff(np.append(starts,len(z['root'])))==counts)
    def rate(v):return np.add.reduceat(np.asarray(v,dtype=np.float64),starts,axis=-1)/counts
    correct=z['rank']==0
    p=rate(correct)
    out=[]
    for i,name in enumerate(gp.NAMES):
        for j,form in enumerate(FORMATS):
            stat=dict(acc=p[i,j],acc_native=correct[i,j,starts],stable=p[i,j]==1,never=p[i,j]==0,
                  same_model=p[i,j]*(1-p[i,j]),lm=rate(z['mass'][i,j]),native_lm=z['mass'][i,j,starts],
                  native_mass=np.exp(z['mass'][i,j,starts]),mass=rate(np.exp(z['mass'][i,j])),
                  top=rate(z['valid_top'][i,j]),native_top=z['valid_top'][i,j,starts],top_a=rate(z['best'][i,j]==0),
                  ties=rate(z['margin'][i,j]==0))
            for t in data.SPLITS:
                mask=z['task']==t
                out.append(dict(split=t,model=name,format=form,n=int(mask.sum()),flagged=z['flag'][mask].sum(),
                           **{k:v[mask].mean() for k,v in stat.items()}))
    write('grid_models.csv',out)
    rows=[];contr=[]
    for i,n in enumerate(qa.SIZES):
        for a,b in qa.CHANGES:
            key=dict(size=n,change=qa.NAMES[a]+'-to-'+qa.NAMES[b])
            x,y=correct[3*i+a],correct[3*i+b]
            old,new=p[3*i+a],p[3*i+b]
            loss=x&~y
            gain=y&~x
            r=rate(loss);u=rate(gain)
            lo=(old-new).clip(0.)
            hi=np.minimum(old,1-new)
            ind=old*(1-new)
            stable=r==1
            assert np.allclose(u-r,new-old)
            assert np.allclose(lo,r-np.minimum(u,r)) and np.all(hi>=r-1e-10)
            assert np.all(ind>=lo-1e-10) and np.all(ind<=hi+1e-10)
            stats=dict(old=old,new=new,net=new-old,r=r,i=u,lower=lo,upper=hi,independent=ind,stable=stable,
                 repeats=r*r,opposite=r*u,old_self=old*(1-old),new_self=new*(1-new),excess=r-lo,
                 any_loss=r>0,any_gain=u>0,bi_direction=(r>0)&(u>0),native_loss=loss[:,starts],native_gain=gain[:,starts],
                 same_order_both=rate(loss[0]&loss[1])[None,:].repeat(2,0),
                 always_joint=(stable[0]&stable[1])[None,:].repeat(2,0),
                 loss_both_orders=r[0:1].repeat(2,0)*r[1:].repeat(2,0))
            for t in data.SPLITS:
                for f,mask in [('all',z['task']==t),('filtered',(z['task']==t)&~z['flag'])]:
                    if not np.any(mask):continue
                    info=dict(**key,split=t,subset=f,n=int(mask.sum()),orders=counts[mask].sum())
                    for j,form in enumerate(FORMATS):
                        vals={k:d[j,mask].mean() for k,d in stats.items()}
                        for al,k in [('p_repeat','repeats'),('p_stable','stable'),('p_reverse','opposite'),
                             ('p_same_other','same_order_both'),('p_stable_joint','always_joint'),('p_other','loss_both_orders')]:
                            vals[al]=vals[k]/vals['r'] if vals['r'] else np.nan
                        rows.append(dict(**info,format=form,**vals))
                    contr.append(dict(**info,
                       net_swing=np.mean(new[1,mask]-old[1,mask]-new[0,mask]+old[0,mask]),
                       lost_diff=np.mean(r[1,mask]-r[0,mask]),matched_both=np.mean(stats['same_order_both'][0,mask]),
                       stable_both=stats['always_joint'][0,mask].sum(),both_lower_bound=np.minimum(lo[0,mask],lo[1,mask]).mean(),
                       originally_decreased=np.sum(lo[0,mask]>0),both_decreased=np.sum((lo[0,mask]>0)&(lo[1,mask]>0))))
    write('grid_pairs.csv',rows);write('grid_joint.csv',contr)
    v=pd.DataFrame(rows)
    main=v[(v['format']=='original')&(v.change=='sft-to-dpo')&(v.subset=='all')]
    print('original main (all), pp')
    print((main.set_index(['size','split'])[['net','native_loss','lower','r','independent','upper','stable','p_stable','p_repeat','p_same_other','p_stable_joint']]*100).round(3).to_string())
    print('fewer than half stable',sum(main.p_stable<.5),'of',len(main))
    x=pd.DataFrame(out)
    s=x.groupby(['split','format']).native_lm.agg(lambda a:a.max()-a.min()).unstack()
    print('native lm ranges',s.to_string(),'fell',(s.prefill<s.original).sum())
    sensitivity=v.pivot(index=['size','split','format','change'],columns='subset',values=['r','stable','lower','net'])
    print('max absolute filtered differences',(100*(sensitivity.xs('filtered',axis=1,level=1)-sensitivity.xs('all',axis=1,level=1)).abs().max()).to_dict())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cached',action='store_true')
    if not p.parse_args().cached:collect()
    with np.load(OUT) as z:metrics(dict(z))
