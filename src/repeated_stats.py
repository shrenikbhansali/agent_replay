"""Read-only scoring of warm, practice and external-table control systems."""
from stats_io import *
import repeated_data as d
import routes as r
from functools import lru_cache
import warnings


@lru_cache(None)
def gold(data,seed):
    pol=d.policies(data,seed)
    _,ev=r.read_file(data,'test',0)
    y={}
    for k in d.EDITS:
        y[k],role=d.evaluation(data,seed,k)
    assert np.array_equal(y['split'][:,0],y['rename'][:,0])
    assert np.array_equal(y['split'][:,0],y['sparse'][:,0])
    assert np.array_equal(y['split'][:,0]!=y['split'][:,1],role!='review')
    assert np.array_equal(y['rename'][:,0]!=y['rename'][:,1],role!='review')
    return y,role,ev,pol


def structural(data,model,seed,arm='partial'):
    y,role,ev,pol=gold(data,seed)
    inputs=[p for p in RUNS.glob(f'route_{data}_{model}_{seed}_{arm}_*/pred.npz')
            if (p.parent/'complete.json').exists() or (p.parent/'recovered.json').exists()]
    if not inputs:return None,None
    assert len(inputs)==1
    p=inputs[0]
    with np.load(p) as reader:
        ps=reader['normal_z']
        out={}
        for edit in d.EDITS:
            tab=np.array([[r.governing(d.view(x,pol,edit),j) for j in (0,1)] for x in ev])
            pred=np.einsum('ni,nbia->nba',ps,np.eye(r.Q,dtype=ps.dtype)[tab])
            if edit=='original':
                assert np.allclose(pred,reader['normal'])
                out[edit]=pred
            else:
                out[edit]=pred[:,1]
                out['deployed']=pred[:,0]
    # Structural system retains a separate policy even with a short customer input.
    # It sees the catalog via the intent prompt and resolves actions outside the LM.
    out['blank']=out['deployed']
    return out,str(p.parent.relative_to(ROOT))


def metrics(data,model,seed,arm,step,pred,path):
    y,role,ev,pol=gold(data,seed)
    assert set(pred)==set(d.EDITS)|{'blank','deployed'}
    blind=pred['blank'].argmax(-1)
    stable=y['rename'][:,0]
    blind_acc=(blind==stable).mean()
    stable_acc=(pred['deployed'].argmax(-1)==stable).mean()
    assert np.allclose(pred['blank'].sum(-1),1)
    for edit in d.EDITS:
        prob=pred['original'] if edit=='original' else np.stack([pred['deployed'],pred[edit]],1)
        with warnings.catch_warnings():
            if edit in ('rename','split'):
                warnings.filterwarnings('ignore',message='Mean of empty slice')
                warnings.filterwarnings('ignore',message='invalid value encountered in scalar divide')
            m=r.score(prob,y[edit],role)
        if edit in ('rename','split'):assert np.isnan(m['unchanged_live'])
        else:assert np.isfinite(m['unchanged_live'])
        change=y[edit][:,0]!=y[edit][:,1]
        zero_match=(blind==stable)&change
        blank_correct_new=(prob[:,1].argmax(-1)==y[edit][:,1])
        yield dict(dataset=data,model=model,seed=seed,arm=arm,step=step,edit=edit,blind=blind_acc,
                   stable=stable_acc,original_old=edit=='original',
                   E_given_blind=blank_correct_new[zero_match].mean() if zero_match.any() and edit!='original' else np.nan,
                   n_zero_match=zero_match.sum() if edit!='original' else 0,
                   **m,path=path)


def collect(require_all=False):
    checks=defaultdict(lambda:defaultdict(set))
    rows=[];costs=[];cases=set();seen=set();controls={}
    for path in sorted(RUNS.glob('repeated_*/complete.json')):
        p=path.parent
        args=load(p/'args.json')
        name,model,seed,arm=[args[k] for k in ['dataset','model','seed','arm']]
        key=(name,model,seed)
        assert (key,arm) not in seen,(key,arm)
        seen.add((key,arm))
        cases.add(key)
        rec=load(p/'data.json')
        comp=load(path)
        assert rec['new_label_count']==8192*(1+(arm=='fresh'))
        assert rec['previous_label_count']==8192*(arm=='replay')
        assert comp['reload']<1e-5
        assert rec['practice_input']==digest(d.DEST/name/str(seed)/'stable.jsonl.gz')
        for k in ('parent','parent_sha','practice_input','example_hash','stable_labels'):
            checks[key][k].add(rec[k])
        if arm in ('same','decoy'):checks[key]['supervised_label_hash'].add(comp['supervised_label_hash'])
        costs.append(dict(dataset=name,model=model,seed=seed,arm=arm,path=str(p.relative_to(ROOT)),
                 **rec,adapter_bytes=comp['adapter_bytes'],train_s=comp['train_s'],elapsed_s=comp['elapsed'],
                 peak_bytes=comp['peak_bytes'],eval_512_s=sum(z['seconds'] for z in comp['evals']['512'].values()),
                 eval_512_tokens=sum(z['tokens'] for z in comp['evals']['512'].values()),**comp['counts']))
        for st in d.CHECKPOINTS:
            if st==0 and arm!='same':continue
            with np.load(p/f'pred_{st}.npz') as f:pred=dict(f)
            rows.extend(metrics(*key,arm if st else 'warm',st,pred,str(p.relative_to(ROOT))))
            if st==0:controls[(*key,'warm',0)]=pred
            elif arm=='separate':controls[(*key,arm,st)]=pred
    for key,kv in checks.items():
        assert all(len(s)==1 for s in kv.values()),(key,kv)
    for key in sorted(cases):
        if require_all:
            assert all((key,arm) in seen for arm in d.ARMS),(key,seen)
        for target in ['partial','fine']:
            value,path=structural(*key,target)
            if value is not None:rows.extend(metrics(*key,target,-1,value,path))
        if (*key,'warm',0) not in controls:continue
        for st in (256,512):
            if (*key,'separate',st) not in controls:continue
            supplied=dict(controls[(*key,'warm',0)])
            supplied['blank']=controls[(*key,'separate',st)]['blank']
            rows.extend(metrics(*key,'switch',st,supplied,'warm explicit plus separate blank'))
    diffs=[]
    for k,arr in group(rows,['dataset','model','seed','step']).items():
        by={(x['arm'],x['edit']):x for x in arr}
        if ('same','split') not in by or ('decoy','split') not in by:continue
        same=by['same','split'];decoy=by['decoy','split']
        check=min(z[j] for z in (same,decoy) for j in ('blind','stable'))>=.85
        check &= max(abs(same[j]-decoy[j]) for j in ('blind','stable'))<=.03
        gain=by['rename','rename']['F']-by['decoy','rename']['F'] if ('rename','rename') in by else np.nan
        loss=same['F']-decoy['F']
        diffs.append(dict(dataset=k[0],model=k[1],seed=k[2],step=k[3],stable_check=check,
            same_minus_decoy_split=loss,rename_minus_decoy_rename=gain,
            forecast_loss_met=bool(check and loss>=.15),forecast_gain_met=bool(gain>=.10)))
    if rows:write('repeated.csv',rows)
    if costs:write('repeated_costs.csv',costs)
    if diffs:write('repeated_contrasts.csv',diffs)
    return rows,diffs


if __name__=='__main__':
    rows,diffs=collect('--all' in sys.argv)
    keys=['dataset','model','arm','step']
    print(*keys,'seeds blind stable F_rename F_split F_sparse R_sparse F_original')
    for key,block in sorted(group(rows,keys).items()):
        if key[-1]==256:continue
        n=len(block)//4
        def val(k,edit='split'):
            return round(100*np.mean([x[k] for x in block if x['edit']==edit]),2)
        print(*key,n,val('blind'),val('stable'),val('F','rename'),val('F'),val('F','sparse'),val('R','sparse'),val('F','original'))
    for z in diffs:
        if z['step']==512:print(z)
