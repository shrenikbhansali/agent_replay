"""Check the staged trial, including first-only access, physical count and estimators."""
from inc import *
import pandas as pd
import inc_stage as stage
import square as sq
import rare
import direct
from inc_risk import FRACTIONS

ID=['sid','branch','mode']
G=['old','branch','mode','percent','task']
BASE=G+['method']
TARGET='regression'


def verify_one(sid):
    task,model,seed=CASES[sid]
    p=directory(sid)
    side,folds,B=stage.assignment(sid)
    n=TEST[task]
    first=stage.find(sid,'first')
    review=stage.find(sid,'review')
    valid=stage.find(sid,'validation')
    request=load(link(sid,'review'))
    committed=load(link(sid,'validation'))
    verdict=load(p/'validated.json')
    assert digest(p/'estimates.csv')==committed['estimates']
    assert committed['request']==digest(link(sid,'review')) and request['first']==digest(first[0]/'complete.json')
    assert committed['review']==digest(review[0]/'complete.json') and request['plan']==digest(p/'plan.csv')
    assert request['trained']==first[0].name and committed['completed']==review[0].name
    assert request['utc']<committed['utc']<verdict['utc']
    assert digest(first[0]/'code/inc_model.py')==digest(review[0]/'code/inc_model.py')==digest(valid[0]/'code/inc_model.py')
    assert first[2]['adapter']==review[2]['adapter']==valid[2]['adapter']
    assert set(first[1])==set(review[1])==set([q+suffix for q in SNAPS for suffix in ('','_rows')])
    z=arrays(p/'validated.npz',verdict['file'])
    req=arrays(p/'request.npz',request['file'])
    bits=arrays(p/'first_bits.npz',request['bits'])
    a,b,c=(q[1] for q in (first,review,valid))
    for j in SNAPS:
        u=j+'_rows'
        assert np.array_equal(a[u],np.where(side==int(j!='old'))[0])
        assert np.array_equal(b[u],req[j])
        assert np.array_equal(np.sort(np.concatenate([a[u],b[u],c[u]])),np.arange(n))
        for obj in [first,review,valid]:
            info=obj[2]['infer'][j]
            assert info['replay_flips']==0 and info['max_error']<1e-4 and info.get('full_diff',0)<1e-4
    estimates=csv_rows(p/'estimates.csv')
    for j in BRANCHES:
        expected=z[j+'_all']
        logged=side*2+expected[np.arange(n),side]
        assert np.array_equal(logged,bits[j])
        q=rare.plan(logged,B,np.random.default_rng(0),folds=folds)
        val=np.zeros(4)
        for i,r in enumerate(q):
            ix=req[f'{j}_{i}']
            assert not r.use_srs and np.isin(ix,r.idx).all() and (logged[ix]==r.orient).all()
            assert (logged[r.idx]==r.orient).sum()>=len(ix)==len(r.selected)
            ell=r.orient
            var=ell//2;t=ell%2
            assert np.isin(ix,b[(j if var==0 else 'old')+'_rows']).all()
            # Independent arithmetic on the now-validated values, without rare.estimate.
            subset=expected[r.idx];s=side[r.idx];count=(s==var).sum()
            def eval_at(a,y):
                idx=2*a+y if var==0 else 2*y+a
                return sq.SCORE[idx]
            y=expected[ix,1-var]
            observed=subset[s!=var,1-var]
            orient=eval_at(1-t,observed).mean(0)
            if len(ix):orient+=(r.log==ell).sum()/count*(eval_at(t,y)-eval_at(1-t,y)).mean(0)
            val+=len(r.idx)/n*orient
        reported=np.array([float(u['estimate']) for u in estimates if u['branch']==j])
        assert np.allclose(reported,val,rtol=0,atol=1e-12)
    return dict(**stage.identity(sid),**{k+'_signature':digest(link(sid,k)) for k in PHASES},receipt=digest(p/'validated.json'),
                old_train=first[2]['train']['old']['source_run'],first=first[0].name,review=review[0].name,validation=valid[0].name,
                planned=request['utc'],committed=committed['utc'],verified=verdict['utc'])


def summary(z):
    out=[]
    for group,h in z.groupby(BASE):
        assert h.sid.nunique()==len(h)
        rms=np.sqrt(np.mean(h.rmse**2))
        s=h.mse_se.mean()/(2*max(rms,1e-30))
        out.append(dict(**dict(zip(BASE,group)),fits=len(h),rms=rms,MC_se_sum=s,first=np.sqrt(np.mean(h.first_rms**2)),
          second=np.sqrt(np.mean(h.second_rms**2)),max_bias=abs(h.mean_error).max(),spent=h.mean_spent.mean(),
          frac_spent=(h.mean_spent/h.B).mean(),p_impossible=h.prob_impossible.mean(),p_empty=h.p_empty.mean(),
          impossible=h.impossible_spend.mean(),diff=h.rare_diff.mean(),pair_se=h.paired_se.mean()))
    return pd.DataFrame(out)


def join(name):
    return pd.concat([pd.read_csv(directory(i)/(name+'.csv')) for i in range(len(CASES))],ignore_index=True)


def run():
    dest=RES/'increment'
    check=[verify_one(i) for i in range(len(CASES))]
    write('increment/receipts.csv',check)
    for name in ('cases','plan','realized','class','compute','estimates'):join(name).to_csv(dest/(name+'.csv'),index=False)
    a=join('cases');b=join('compute');s=join('realized');plan=join('plan')
    assert not a.duplicated(ID).any()
    assert len(a)==32 and len(s)==64 and len(plan)==32 and len(b)==88
    z=pd.concat([pd.read_csv(dest/f'risks_{i}.csv') for i in range(8)],ignore_index=True)
    assert not z.duplicated(['sid',*BASE]).any() and (z.max_spent<=z.B).all()
    assert np.all(z.reps==65536) and np.all(z.rmse>=0)
    assert np.array_equal(z.B,(z.n*z.percent/100+1e-7).astype(int))
    assert z[z.reps==65536].rmse.notna().all()
    z.to_csv(dest/'combined.csv',index=False)
    y=summary(z)
    y.to_csv(dest/'pooled.csv',index=False)
    for pc in FRACTIONS:
        val=y[(y.task==TARGET)&(y.percent==pc)].pivot(index='method',columns=['old','branch','mode'],values='rms')
        print('equal-weighted pp',pc,(val*100).round(4).to_string())
    group=z[(z.method=='cross_rare')&(z.percent==.2)&(z['mode']=='all')]
    r=s.merge(group[['sid','branch','task','B','rmse','prob_impossible','mean_spent']],on=['sid','branch','task','B'],validate='1:1')
    assert len(r)==len(s)
    r.to_csv(dest/'physical.csv',index=False)
    print('physical draws')
    print(r[r.task==TARGET][['old','model','seed','branch','B','spent','impossible','estimate','actual','error','rmse','prob_impossible']].round(5).to_string(index=False))
    print('physical RMS')
    print(r[r.task==TARGET].groupby(['old','branch']).agg(spent=('spent','sum'),impossible=('impossible','sum'),
               actual=('sq_error',lambda x:100*np.sqrt(x.mean())),expected=('rmse',lambda x:100*np.sqrt((x*x).mean()))).to_string())
    print('accuracy summary')
    print(a.groupby(['old','branch','mode'])[['x_acc','y_acc','new_acc','pred_new','n01','n10']].mean().round(6).to_string())
    print('counts',b.groupby('stage')[['n','tokens','padded','dummy','replay','replay_tokens','replay_padded','ties','train_examples','train_tokens','train_padded','train_s']].sum().astype(int).to_string())
    print('time',b.drop_duplicates('run').groupby('stage')[['total','load']].sum())
    print('largest replay diff',b.max_error.max())
    assert np.all(b.replay_flips.fillna(0)==0)
    assert b[(b.stage=='review')].n.sum()<=s[s.task==TARGET].spent.sum()
    assert b.n.sum()==sum((3*TEST[j]+2*TEST[1-j]) for j,model,seed in CASES)
    p=z[(z.method=='cross_rare')&(z.percent==.2)&(z.task==TARGET)&(z.branch=='sequential')&(z['mode']=='all')]
    for task,h in p.groupby('old'):
        m=y[(y.percent==.2)&(y.task==TARGET)&(y.old==task)&(y.branch=='sequential')&(y['mode']=='all')].set_index('method')
        print(task,'baseline/drop/majority impossible/ratio',h.x_acc.mean(),(h.x_acc-h.y_acc).mean(),
              int((h.prob_impossible>.5).sum()),m.loc['direct_rare','rms']/m.loc['cross_rare','rms'])
    print('literal p2 all complete and independent replay arithmetic agrees')


if __name__=='__main__':run()
