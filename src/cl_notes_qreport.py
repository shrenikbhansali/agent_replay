"""Accuracy on identical original messages under a same-name exchange of training history."""
from cl_notes_reader import *
from cl_notes_qprep import setup,manifest
from cl_delta_report import save,grouped
from cl_personas import normal,quality,tokens,overlap,fractional
import numpy as np
from collections import defaultdict
import argparse
def audit(m,s):
    x,keys,sources=setup(m,s)
    assert read(m,s)==x and loads(qpath(m,s,'key'))==keys
    proof=loads(qpath(m,s,'proof'))
    assert sources==proof['sources'] and proof['key']==sha(qpath(m,s,'key'))
    assert proof['commit']==sha(PROOF)
    d=rfolder(m,s);info=loads(d/'complete.json')
    assert info['reader']=='olmo7'and info['disabled']and info['counts']['steps']==0 and info['counts']['train']==0
    assert (m,s)==(info['model'],info['seed']) and info['input']==proof['input']
    for v in ('tokens','proof'):assert sha(qpath(m,s,v))==info[v]
    assert info['score']==sha(d/'logits.npy')
    a=np.load(d/'logits.npy',allow_pickle=False)
    assert a.shape==(len(x),4)and np.isfinite(a).all()
    for p,h in loads(d/'hashes.json').items():assert sha(d/'code'/p)==h
    return keys,a.reshape(-1,4,4).astype(np.float64),dict(model=m,seed=s,run=d.name,seconds=info['seconds'],
           n=len(x),tokens=info['counts']['eval'],proof=info['proof'],meta=sha(d/'complete.json'))

def outcomes(m,s):
    keys,scores,details=audit(m,s)
    qa={j:fetch(j,'qa')for j in set(r['seed']for r in keys)}
    stats=[];lookup={}
    for r in keys:
        seed=r['seed'];j=r['j'];h=r['history'];key=r['method']
        opts=qa[seed][j]['options']
        perm=r['perm'];vals=scores[r['idx']]
        assert perm==sort_options(seed,j)and all(sorted(p)==list(range(4))for p in zip(*perm))
        aligned=np.take_along_axis(vals,np.argsort(perm,axis=1),axis=1)
        gold=[p.index(0)for p in perm]
        assert np.array_equal(aligned[:,0],vals[np.arange(4),gold])
        pred=aligned.argmax(-1)
        assert np.array_equal(pred,[p[int(row.argmax())]for p,row in zip(perm,vals)])or any(sum(a==a.max())>1 for a in vals)
        total=aligned.mean(0);ties=int(sum(total==total.max())>1)
        # Ties in aggregate get equal credit among the winners.
        pooled=fractional(total.tolist())
        direct=np.mean([fractional(u.tolist())for u in aligned])
        token=tokens(r['note'])
        lex=fractional([overlap(token,tokens(a))for a in opts])
        length=fractional([len(normal(a).split())for a in opts])
        z=total-total.max()
        row=dict(model=m,seed=seed,stage=r['stage'],method='free'if key.startswith('free')else key,
                 view=key,cue=r['cue'],history=h,q=j,i=r['i'],note=fp(r['note']),winner=int(total.argmax()),
                 pooled=pooled,direct=float(direct),every=int((aligned[:,0,None]>aligned[:,1:]).all()),
                 lexical=lex,longest=length,tie=ties,prob=float(np.exp(z)[0]/np.exp(z).sum()))
        stats.append(row)
        address=(r['stage'],seed,j,h,key,r['cue'])
        assert address not in lookup
        lookup[address]=row
    return stats,lookup,details

def show(m,seeds,label):
    assert manifest()
    dest=OUT/('note_qa_'+m+label)
    logs=defaultdict(list);lookup={}
    options=[0]if m=='reference'else seeds
    if m!='reference':
        _,reference,_=outcomes('reference',0)
    for s in options:
        rows,d,c=outcomes(m,s);logs['choices'].extend(rows);logs['cost'].append(c)
        lookup.update(d)
    if m=='reference':reference=lookup
    scores='pooled direct every lexical longest tie prob'.split()
    group=['model','stage','method']
    for addr,r in lookup.items():
        if r['cue']!='right':continue
        stage,s,j,h,key,cue=addr
        neg=lookup[(*addr[:-1],'wrong')]
        empty=reference['ref',s,j,h,'ref','none'];truth=reference['ref',s,j,h,'ref','right']
        assert neg['i']==r['i']==truth['i'] and r['longest']==neg['longest']==empty['longest']
        if r['note']==neg['note']:assert all(r[z]==neg[z]for z in scores)
        t=dict(model=m,stage=stage,method=r['method'],seed=s,q=j,h=h,view=key,
               changed_note=int(r['note']!=neg['note']),changed=int(r['winner']!=neg['winner']))
        for nm,rule in (('right',r),('wrong',neg),('empty',empty),('true',truth)):
            for z in scores:t[nm+'_'+z]=rule[z]
        for suffix,row in [('opposite',neg),('empty',empty),('true',truth)]:
            for z in scores:t['gain_'+suffix+'_'+z]=r[z]-row[z]
        logs['utility'].append(t)
    vals=list(logs['utility'][0])[7:]
    logs['split']=list(grouped(logs['utility'],group+['seed'],vals))
    logs['mean']=list(grouped(logs['split'],group,vals,True))
    for v in logs['mean']:
        if v['method']in ('ref','free','32_match_4','64_c_match_4','32_center_4'):
            print(v['stage'],v['method'],*(round(v[z],4)for z in
                  'right_pooled wrong_pooled empty_pooled gain_opposite_pooled gain_empty_pooled right_lexical right_longest right_tie'.split()))
    for k,rows in logs.items():save(dest/(k+'.csv'),rows)
    print('verified paired native utility',m,len(logs['choices']),len(logs['utility']))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=('reference','olmo1','olmo7'))
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    p.add_argument('--label',default='')
    a=p.parse_args()
    assert a.label or tuple(a.seeds)==SEEDS
    show(a.model,a.seeds,a.label)
