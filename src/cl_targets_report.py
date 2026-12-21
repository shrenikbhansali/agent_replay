"""Verify frozen policy arrays and the ability to follow them after parameter updates."""
import cl_orderset_report as earlier
from cl_targets import *
from cl_delta_report import save,grouped,DEST
import argparse
def audit(m,s,h,k):
    if k not in VARIANTS:
        return earlier.audit(m,s,h,k)
    p=locate(m,s,h,k)
    a=load(p/'complete.json')
    assert tuple(a[key] for key in ('model','seed','h','arm'))==(m,s,h,k)
    assert a['corpus']==sha(FEED)and a['proof']==sha(PROOF)
    assert all(sha(p/'code'/t)==x for t,x in load(p/'hashes.json').items())
    assert a['answers']==sha(p/'answers.json')and a['scores']==sha(p/'scores.npz')
    assert a['adapter']==sha(p/'adapter/adapter_model.safetensors')
    assert sha(p/'curve.npy')==a['curve']
    arr=np.load(p/'curve.npy',allow_pickle=False)
    assert arr.shape==(N,2)and np.isfinite(arr).all()
    y=proof(s,h,k);log=training(s,h,k)
    assert y['train']==fp(log)==a['train']['fp']and a['train']['rows']==len(log)==int(y['rows'])
    assert a['train']['batches']==a['counts']['steps']==N
    assert a['train']['tokens']==a['counts']['train'] and a['train']['pad']==a['counts']['train_padded']
    if k!='warm':
        old=locate(m,s,h,'batch')
        assert a['parent']==old.name and a['parent_sha']==sha(old/'complete.json')
        assert load(old/'hashes.json').items()<=load(p/'hashes.json').items()and a['exact_restore']
    other=proof(s,1-h,k)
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
    assert a['collection']==sha(EVID)
    values,meta=storefile(m,s,h,k)
    assert a['target']==meta['target'] and a['evidence']==meta['evidence']
    assert a['train']['encoded']==y['encoded'] and a['train']['tokens']==int(y['tokens'])
    pre,digest,pr,ph=source(m,s,h)
    assert digest==a['evidence'] and pr==a['parent'] and ph==a['parent_sha']
    assert np.allclose(panel_targets(k,pre[:,:,1]-pre[:,:,0]),values,atol=1e-10,rtol=0)
    cost=dict(model=m,seed=s,h=h,arm=k,run=p.name,seconds=a['seconds'],train_s=a['train_s'],decode_s=a['decode_s'],
        score_s=a['probe_s'],peak=a['peak_mib'],truncated=int(cut.sum()),eligible=len(words),
        scored=a['train']['scored'],reload='',restore=a['exact_restore'],**a['counts'])
    return cost,dict(words=words,ids=ids,cut=cut,**data)
def fidelity(m,arms,label):
    dest=DEST/f'targets_{m}{label}'
    estimates={};forecasts=[]
    for s,h in product(SEEDS,(0,1)):
        initial,_,_,_=source(m,s,h)
        z=initial[:,:,1]-initial[:,:,0]
        Y=policy(s,h)
        for k in ['fixed',*arms]:
            a=panel_targets(k,z).reshape(-1,2,8)
            for j,d in enumerate(DOMAIN):
                for idx,name in enumerate(register(s)['old']):
                    p=a[:,j,idx]
                    q=float(p.mean());guess=int(q>.5)
                    key=s,h,k,d,name
                    estimates[key]=guess
                    forecasts.append(dict(model=m,seed=s,h=h,arm=k,domain=d,client=name,target=Y[name,d],
                         pref=guess,support=q,accurate=int(guess==Y[name,d]),fixed=int(np.all(p==p[0]))))
    rows=[]
    with (dest/'old.csv').open()as f:
        for r in csv.DictReader(f):
            k=r['arm']
            if k not in [*arms,'fixed']:continue
            s,h=int(r['seed']),int(r['h'])
            d=r['domain'];name=r['client']
            guess=estimates[s,h,k,d,name]
            y=1-int(r['price'])
            rows.append(dict(arm=k,seed=s,h=h,domain=d,client=name,accurate=int(guess==y),
                   follows=int(int(r['choice'])==guess),success=int(r['correct']),valid=int(r['valid'])))
    assert len(rows)==len(forecasts)*64
    for tag,fields in [('agreement',['arm']),('conditioned',['arm','accurate']),('paired',['arm','seed'])]:
        save(dest/(tag+'.csv'),list(grouped(rows,fields,['follows','success','valid','accurate'])))
    save(dest/'estimates.csv',forecasts)
    for v in grouped(rows,['arm'],['follows','accurate','success']):
        print(v['arm'],*[round(100*v[k],2)for k in ('follows','accurate','success')])
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('model',choices=('olmo1','olmo7'))
    cli.add_argument('--check',action='store_true')
    a=cli.parse_args()
    if a.check:
        d=DEST/f'orderset_{a.model}'
        earlier.collect(a.model,['warm','batch',*base.VARIANTS],SEEDS,'_audit',reader=audit,group='targets')
        tmp=DEST/f'targets_{a.model}_audit'
        observed=list(tmp.glob('*.csv'))
        assert len(observed)>=30
        for f in observed:assert sha(d/f.name)==sha(f),f
        print('matched all',len(observed),'original report files')
    else:
        earlier.collect(a.model,['warm','batch',*base.VARIANTS,*VARIANTS],SEEDS,'',reader=audit,group='targets')
        fidelity(a.model,VARIANTS,'')
