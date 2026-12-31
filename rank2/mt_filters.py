"""Can output-side validity checks explain WMT development reversals?"""
import os,json
from pathlib import Path
from collections import Counter
import numpy as np
from rank2.mt_enroll import ROOT,sha,path,lines
from rank2.mt_data import samples,metadata,SEL
from rank2.mt_eval import group_weights,top
from rank2.mt_verify import check
from rank2.mt_lock import verify
from rank2.mt_inference import Resampling,SEED,DRAWS,average,interval
from rank2.incoming import percentile,LOCK
from rank2.label_lock import check_incoming
from rank2.translation_filter import TranslationFilter
from rank2.menu import historical
from rank2.route import scale
from rank2.decision import save
MODES=['none','blank','format','conservative','allow_msa','strict']
POL=['History','Pair','Full','Borda','Zmean','Zmedian','Uniform','BestAvailable']
def gates(f,p,d):
    key=p.year
    src=lines(path(f'{key}/sources/{p.lp}.txt'),p.n)
    texts=[lines(path(f'{key}/system-outputs/{p.lp}/{s}.txt'),p.n) for s in p.sys]
    assert d.systems==p.sys
    g=[f.inspect(src[i],[u[i] for u in texts],p.lp) for i in d.indices]
    assert all(u.target_label==g[0].target_label and u.target_label is not None for u in g)
    out={'none':np.ones(d.scores.shape[:2],bool)}
    for mode in MODES[1:]:
        out[mode]=np.array([u.mask('conservative',allow_msa=True) if mode=='allow_msa' else u.mask(mode)
                         for u in g])
    assert not (out['format']&~out['blank']).any()
    return out,g

def serve(s,keep):
    assert s.shape[:2]==keep.shape and np.isfinite(s).all()
    ok=keep|(~keep.any(1,keepdims=True))
    p=top(np.where(ok[:,:,None],s,-np.inf))
    assert np.allclose(p.sum(1),1.) and not p[~ok].any()
    return p

def scores(b,scaled,h,y):
    return np.dstack([h,percentile(b).mean(2),scaled.mean(2),np.median(scaled,2),
                      np.zeros_like(h),y,b])

def run():
    report=check()['analyses']['main']['panels']
    selected=verify()['panels'];admit=check_incoming()['panels']
    meta=metadata()
    A={d.key:d for d in samples('select',meta=meta)}
    B={d.key:d for d in samples('assess',meta=meta)}
    rng=Resampling(B)
    f=TranslationFilter.from_path()
    root=Path(os.environ['RANK_PRIVATE'])
    results={};agg={m:[] for m in MODES}
    allcases={m:[] for m in MODES}
    for p in meta[0]:
        if p.key not in B or B[p.key].unit!='esa':continue
        k=p.key;d=B[k];a=A[k]
        assert d.fingerprint()==report[k]['fingerprint'] and a.fingerprint()==selected[k]['fingerprint']
        masks,obs=gates(f,p,d)
        w=group_weights(d.groups);view=rng.view(d,w);v=group_weights(a.groups)
        b=d.scores;y=d.grade()
        mu=v@a.grade()
        h=historical(mu,len(y))
        _,z=scale(a.scores,b,v)
        s=scores(b,z,h,y)
        choices=selected[k]['choices']
        take=[0,6+choices['Pair']['choice'],6+choices['Full']['choice'],1,2,3,4,5]
        results[k]=rec=dict(n=len(y),target=obs[0].target_label,rules={},additions={})
        raw=serve(s,masks['none'])
        estimates={}
        for m,r in masks.items():
            full=serve(s,r)
            estimates[m]=view.reduce(np.einsum('nt,ntj->nj',y,full))
            est=estimates[m][take]
            agg[m].append(est)
            shift=est-estimates['none'][take]
            removed=np.einsum('n,ntj,nt->j',w,raw,~r)[take]
            rec['rules'][m]=dict(value=est.value.tolist(),shift=shift.value.tolist(),ci=interval(shift.draw),
                rejection=removed.tolist(),fallback=float(w@(~r.any(1))),excluded=int((~r).sum()),
                oracle_raw=float(estimates[m].value[6:].max()),fraction=float(w@(~r).mean(1)))
            if m=='none':
                for j,name in enumerate(['FixedSystem','Pair','Full']):
                    assert abs(est.value[j]-report[k]['scores'][name]['value'])<1.e-8
        if k in admit:
            for i,model in enumerate(d.systems):
                sub=np.arange(len(mu))!=i
                # The historical system has not seen the entrant. As an entry
                # control it remains on the incumbent set and can never move.
                c=admit[k][model]['choice']
                ids=[6+c['Pair'],6+c['Full'],1,2,3]
                short=scores(b[:,sub],z[:,sub],h[:,sub],y[:,sub])
                rec['additions'][model]=job={}
                for m,mask in masks.items():
                    full=serve(s,mask)
                    small=serve(short,mask[:,sub])
                    Y=np.einsum('ntj,nt->nj',full[:,:,ids],y)
                    X=np.einsum('ntj,nt->nj',small[:,:,ids],y[:,sub])
                    loss=w@(X-Y)
                    row=dict(difference=loss.tolist(),full=(w@Y).tolist(),incumbent=(w@X).tolist(),
                        keep=float(w@mask[:,i]),chosen=(w@full[:,i,ids]).tolist(),
                        all_rejected=float(w@(~mask.any(1))))
                    if model=='Shy' and d.lp=='en-bho_IN':
                        contrast=np.column_stack([X-Y,Y[:,1]-Y[:,0],X[:,1]-X[:,0],
                            (Y[:,1]-Y[:,0])-(X[:,1]-X[:,0])])
                        row['ci']=interval(view.reduce(contrast).draw)
                        row['interaction']=float(w@contrast[:,-1])
                        row['label_counts']=dict(Counter(q.slots[i].label or 'absent' for q in obs))
                        row['kept_rows']=int(mask[:,i].sum())
                    job[m]=row;allcases[m].append(loss)
        print('done',k,len(y),flush=True)
    assert len(results)==23
    macro={}
    for m in MODES:
        vals=average(agg[m]);shift=vals-average(agg['none'])
        loss=np.array(allcases[m])
        assert loss.shape==(253,5)
        macro[m]=dict(grade=vals.value.tolist(),shift=shift.value.tolist(),ci=interval(shift.draw),
            harm=(loss>10).sum(0).tolist(),maximum=loss.max(0).tolist(),minimum=loss.min(0).tolist())
    z=dict(job=os.environ['SLURM_JOB_ID'],seed=SEED,draws=DRAWS,locks=[sha(SEL),sha(LOCK)],
        code={x:sha(ROOT/'rank2'/x) for x in ['translation_filter.py','mt_filters.py','menu.py','route.py']},
        policies=POL,addition_order=POL[1:6],summary=macro,panels=results)
    save(root/'mt_filters.json',z)
    print('PASS',len(results),len(allcases['none']))
if __name__=='__main__':run()
