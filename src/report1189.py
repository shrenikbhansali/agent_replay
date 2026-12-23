"""Individual and symmetric effects of exchanging demonstrated actions at identical histories."""
import sqlite3,sys
from pathlib import Path
import numpy as np
import report1186 as r
import switch1189 as w
from intervals1168 import Paired
from bxproof import ROOT,sha,load,freeze
# Original I,A followed by edited I,A. Positive B favors the I action.
TERMS={'before':[1,-1,0,0],'after':[0,0,1,-1],'gain_A':[0,-1,0,1],'loss_I':[1,0,-1,0],
       'B':[.5,-.5,-.5,.5],'remaining':[.5,-.5,.5,-.5]}
def contrasts(y):
    vals={k:np.tensordot(np.asarray(v),y,axes=(0,0))for k,v in TERMS.items()}
    assert np.allclose(vals['B']+vals['remaining'],vals['before'])
    assert np.allclose(vals['gain_A']+vals['loss_I'],2*vals['B'])
    return vals
def effect(y,ci):
    assert y.shape==(len(ci.seeds[0]),212,2,len(r.SCORES))
    return {m:{v:ci.effect(z,100 if j<2 else 1)for v,z in
         [('none',y[:,:,0,j]),('cue',y[:,:,1,j]),('interaction',y[:,:,0,j]-y[:,:,1,j])]}
         for j,m in enumerate(r.SCORES)}
def validate(runs,original,changed,kind,inv):
    a,b=runs[original],runs[changed]
    x,y=a['inputs'],b['inputs']
    assert a['args']+[kind]==b['args'] and (a['before'],a['device'])==(b['before'],b['device'])
    assert x=={k:y['old'][k]for k in x}
    assert x['order']==y['order']and y['change']==kind
    assert y['edited']==(inv['A']['initial']if kind=='first'else inv['slots'])
    assert y['stats']['n']==inv['examples'] and x['stats']['steps']==y['stats']['steps']
    swapped=kind in ('swap','first')
    assert (x['labels']!=y['labels'])==swapped and (y['orig_prompts']==y['prompts'])==swapped
    if kind in ('swap','hide'):assert inv['paired']==y['indices']
    return dict(n=y['edited'],positions=y['indices'],residual=y['matched_residual'],
                output=y['stats']['out']-x['stats']['out'])
def compute(groups,runs,index):
    inventory=load(w.OUT/'inventory.json')['design']
    panels={};by_mode={};paired={}
    for prefix in sorted({key[:5]+key[6:]for key in index if key[-1]!='original'}):
        m,donor,view,subset,rate,mode,kind=prefix
        inv=inventory[donor+'/'+view]
        fits=[index.get(prefix[:5]+(arm,mode,op),{})for op in ('original',kind)for arm in ('I','A')]
        seeds=sorted(set.intersection(*(set(f)for f in fits)))
        assert seeds,prefix
        checks={}
        for seed in seeds:
            jobs=[f[seed]for f in fits]
            pair=[validate(runs,jobs[j],jobs[j+2],kind,inv)for j in range(2)]
            if kind in ('swap','first'):
                assert pair[0]['positions']==pair[1]['positions']and sum(p['output']for p in pair)==0
            checks[seed]=pair
        y=np.stack([r.arr(runs,f,seeds)for f in fits])
        ci=paired.setdefault(len(seeds),Paired(groups,len(seeds),1189))
        z=contrasts(y)
        label='/'.join(prefix)
        result=dict(seeds=seeds,checks=checks,means=y.mean(axis=(1,2)).tolist(),
                    wins=y[:,:,:,:,0].sum(axis=2).tolist(),contrasts={k:effect(v,ci)for k,v in z.items()})
        result['transitions']={}
        for j,arm in enumerate(['I','A']):
            result['transitions'][arm]={v:ci.change(y[j+2,:,:,k,0],y[j,:,:,k,0])for k,v in enumerate(r.VIEWS)}
        panels[label]=result
        by_mode[prefix]=dict(zip(seeds,z['B'],strict=True))
        s=result['contrasts']['B']['win']
        print(label,seeds,'B',*[[round(a,2)for a in (s[v]['mean'],*s[v]['interval'])]for v in r.VIEWS],
              'before/after',*[round(result['contrasts'][key]['win']['none']['mean'],2)for key in ('before','after')],flush=True)
    extra={}
    for prefix,values in by_mode.items():
        if prefix[-2:]!=('cue','swap'):continue
        other=by_mode.get(prefix[:-2]+('none','swap'),{})
        seeds=sorted(set(values)&set(other))
        if not seeds:continue
        cu=Paired(groups,len(seeds),1189)
        extra['/'.join(prefix[:-2])]=dict(seeds=seeds,display_change_in_B=effect(
               np.stack([values[k]-other[k]for k in seeds]),cu))
    assert panels
    return panels,extra
def run(name,tags):
    x=contrasts([9,6,6,9])
    assert x['B']==3 and x['remaining']==0 and contrasts([9,6,9,6])['B']==0
    groups,units,runs,index=r.fetch(tags,True)
    panels,extra=compute(groups,runs,index)
    sources={f.name:sha(f)for f in [Path(__file__),Path(w.__file__),w.PLAN,Path(r.__file__),
                        w.OUT/'inventory.json',ROOT/'src/intervals1168.py',ROOT/'src/bxproof.py']}
    subset={k:v for k,v in runs.items()if any('/'.join(v['args'][i]for i in (0,3,4,6,8,7))+'/' in p for p in panels)}
    freeze(w.OUT/(name+'.json'),dict(sources=sources,units=units,terms=TERMS,runs=subset,
                                       estimates=panels,interactions=extra))
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
