"""Withheld name diagnostics on training inputs. Oracle labels stored separately."""
from cl_catalog_cache import *
from cl_delta import data as corpus,wording,default
from cl_delta_report import save,DEST,grouped
from cl_address import find
import argparse

def compare(stored,want):
    with np.load(stored)as f:
        assert set(f.files)==set(want)
        for k,v in want.items():
            assert np.allclose(f[k],v,atol=1e-10,rtol=0.),k

def audit(ds,model,s,create=False):
    prev,d=archive(ds,model,s)
    source=find(ds,model,s)
    assert d['parent']==source.name and sha(source/'complete.json')==d['parent_hash']
    h=history(ds,s);info=prepare(h);plan=design_for(info,ds,s)
    assert (fp(h),fp(info))==(d['log'],d['catalog'])
    assert info['items']==load(prev/'catalog.json')['items']
    compare(prev/'layout.npz',plan)
    with np.load(prev/'observed.npz')as f:
        observations=dict(f)
    choices,diagnostic=infer(info,plan,observations)
    compare(prev/'diagnostics.npz',diagnostic)
    compare(prev/'decisions.npz',choices)
    ref=build(info,h,choices,ds,s,'consistent')
    assert fp(ref)==d['rows']==fp(load(prev/'examples.json'))
    targets=training_targets(ref,observations['soft'],observations['agree'])
    allrows={a:build(info,h,choices,ds,s,a)for a in (*CAT,'uniform')}
    for arm in (*BASE,'literal'):targets[arm]=simple(allrows[arm])
    compare(prev/'targets.npz',targets)
    # All nonprivileged rows and labels have already been committed. Load training annotations now.
    look={x[0]:x for x in corpus(ds,s,'new','train')}
    actual=np.array([wording(look[h[i][2]][2]['labels'][look[h[i][2]][3]])for i,j in info['rows']])
    u=np.array([j for i,j in info['rows']]);b=np.array([h[i][1]for i,j in info['rows']])
    assert all(default(look[h[i][2]])==h[i][1]for i,j in info['rows'])
    for row,truth in zip(ref,actual):
        assert truth in info['catalog'][info['items'][row['unit']]['service']]
    counts=np.bincount(u)
    assert counts.min()>0
    uid=np.unique(u,return_index=True)[1]
    tags=dict(ds=ds,model=model,seed=s)
    keys=[];measures=[];effort=[]
    directory=DEST/('catalog_'+model)
    directory.mkdir(parents=True,exist_ok=True)
    for k,z in d['queries'].items():effort.append(dict(**tags,kind=k,job=prev.name,tokens=z['tokens'],count=z['rows'],seconds=z['seconds']))
    for method,picks in choices.items():
        mapping=np.array([info['catalog'][row['service']][j]for row,j in zip(info['items'],picks)])
        good=mapping[u]==actual
        keys.append(dict(**tags,method=method,n=len(u),unique=len(uid),correct=good.mean(),unique_correct=good[uid].mean(),
                    panel_selected=(picks==choices['panel']).mean(),unmatched=diagnostic['no_agree'].mean(),
                    agrees=diagnostic['agree'][np.arange(len(picks)),picks].mean(),conflicting=diagnostic['ambiguous'].sum(),
                    empty=diagnostic['empty'].sum(),excluded=diagnostic['blocked'][np.arange(len(picks)),picks].mean(),
                    tied=diagnostic['tied'].mean(),any_block=diagnostic['blocked'].any(-1).mean()))
    oracle=None
    for a in ('consistent',*[k for k in allrows if k!='consistent']):
        if a=='literal':continue # Customer identity replaced, no held-out intent attached to this synthetic query.
        rows=allrows[a];truth=[];address=[];found=[]
        for r,g,y in zip(rows,actual,b):
            _,names,val,_=inspect_prompt(r['text'])
            address.append(names[r['slot']]==g);found.append(g in names)
            truth.append(val[names.index(g)]if g in names else int(y))
        y=np.array(truth);found=np.array(found);address=np.array(address)
        if a=='consistent':
            oracle=y
            dest=directory/f'oracle_{ds}_{s}.npz'
            if create and not dest.exists():np.savez(dest,y=y,hash=sha(prev/'complete.json'),input_fp=d['rows'])
            with np.load(dest)as f:
                assert np.array_equal(f['y'],y) and str(f['hash'])==sha(prev/'complete.json')and str(f['input_fp'])==d['rows']
        if a in ('soft','anchor','usual','oracle'):
            assert fp(rows)==d['rows']and np.array_equal(y,oracle)
        if a=='oracle':labels=np.eye(3)[y]
        elif a=='uniform':labels=simple(rows)
        else:labels=targets[a]
        correct=labels.argmax(1)==y
        goal=y!=b;go=labels.argmax(1)!=b
        def rate(test,mask):
            return test[mask].mean() if mask.sum() else float('nan')
        measures.append(dict(**tags,method=a,n=len(y),hit=address.mean(),present=found.mean(),forced=goal.mean(),
                              moves=go.mean(),accuracy=correct.mean(),tv=1-labels[np.arange(len(y)),y].mean(),
                              precision=rate(correct,go),recall=rate(correct,goal),other_error=rate(~correct,~found),
                              confirm_error=rate(~correct,found & ~goal),unaffected_error=rate(~correct,~goal)))
    return keys,measures,effort

def study(model='olmo1',seeds=SEEDS,dsets=DSETS,create=False,save_all=True):
    k=[];e=[];t=[]
    for ds,s in product(dsets,seeds):
        u,v,w=audit(ds,model,s,create)
        k+=u;e+=v;t+=w
        print(ds,s,[(x['method'],round(x['correct'],3))for x in u])
    dest=DEST/('catalog_'+model)
    for label,data in [('keys',k),('labels',e),('read',t)]:
        cols=['ds','model','method'if label!='read'else'kind']
        fields=[name for name in data[0] if name not in cols+['seed','job']]
        agg=list(grouped(data,cols,fields,True))
        if save_all:
            save(dest/(label+'.csv'),data)
            save(dest/(label+'_means.csv'),agg)
        for x in agg:
            if label=='keys':print(x['ds'],x['method'],*(round(x[h],3)for h in ['correct','unique_correct','panel_selected','any_block']))
            if label=='labels':print(x['ds'],x['method'],*(round(x[h],3)for h in ['accuracy','forced','precision','recall','other_error']))
    print('checked',len(k),len(e),len(t))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='olmo1');p.add_argument('--create',action='store_true')
    p.add_argument('--ds',choices=DSETS);p.add_argument('--seed',type=int);a=p.parse_args()
    study(a.model,[a.seed]if a.seed else SEEDS,[a.ds]if a.ds else DSETS,a.create,not(a.ds or a.seed))
