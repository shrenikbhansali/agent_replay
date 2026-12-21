"""One more paid call. No ground truth used to choose a table or condition a prompt."""
from pathlib import Path
from itertools import product
from catalog_models import calibrated
from bundle_plan import OUT,prep as origin,plan as original,ARMS,load,read,table_text,message,htxt,docwrite,tie,scores,randomstream
import numpy as np,sys
def prep(version):return OUT/f'follow264_{version}'
def models(v):
    if v=='small':
        return ['random','olmo1','olmo7','learn1']
    if v=='large':return ['learn7','olmo13','bm25']
    raise ValueError(v)
def newarms(v):return [k+'_'+m for k in models(v) for m in ARMS]
def guides(v):
    choices={}
    for k in models(v):
        if k=='random':continue
        if k.startswith('olmo'):choices[k]=scores(k,'questions')
        elif k.startswith('learn'):
            raw,_,_=calibrated('olmo'+k[-1],'orig')
            choices[k]=raw['cycle_96']
        elif k=='bm25':
            from catalog_models import baseline
            choices[k]=baseline()['bm25']
        else:raise ValueError(k)
    return choices
def add_item(log,ranking):
    extra=[int(j)for j in ranking if j not in log]
    return log+extra[:1]
def earlier(v):
    yield origin('olmo7')
    if v=='large':yield prep('small')
def design(v):
    # Replay the existing evaluation starts; uncalled outcomes are unavailable to the extra-step learner.
    d=origin('olmo7')
    plan=load(d/'manifest.json')
    prev=[load(u/'prompts.json')for u in earlier(v)]
    past={k:v for pool in prev for k,v in pool.items()}
    assert sum(map(len,prev))==len(past)
    guideset=guides(v)
    cat=read('catalog');lookup=read('requests')
    out=[];prompts={}
    for row in plan:
        i=row['i'];db=row['db'];q=lookup[i][2];j=row['u']
        menu=cat[db];n=len(menu['names'])
        perm=tie(db,n)
        orders={'random':randomstream(264,'extra',i).permutation(n)}
        orders.update({t:perm[np.argsort(-source[db][j][perm],kind='stable')]for t,source in guideset.items()})
        keys={};traces={}
        for key,a in product(models(v),ARMS):
            lbl=key+'_'+a
            order=orders[key]
            original=row['log'][a]
            log=add_item(original,order)
            assert len(log)==min(len(original)+1,n) and len(log)==len(set(log))
            cols=[table_text(menu['originals'][t],menu['columns'][t])for t in sorted(log)]
            text=message(menu['originals'],cols,q)
            k=htxt(text)
            keys[lbl]=k;traces[lbl]=log
            if k in past:assert past[k]==text
            else:assert prompts.setdefault(k,text)==text
        out.append(dict(i=i,db=db,u=j,g=row['g'],hit=row['hit'],log=traces,key=keys))
    return out,prompts
def run(v):
    dst=prep(v);dst.mkdir(exist_ok=True)
    manifest,prompts=design(v)
    print('prompts',len(manifest),len(newarms(v)),len(prompts),len(set(k for r in manifest for k in r['key'].values())))
    print('manifest',docwrite(dst/'manifest.json',manifest))
    print('prompts',docwrite(dst/'prompts.json',prompts))
if __name__=='__main__':run(sys.argv[1])
