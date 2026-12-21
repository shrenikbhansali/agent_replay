"""Inject a familiar value while preserving every slot's binary implication."""
import argparse
from pathlib import Path
from dataclasses import replace
import gzip
import json
import csv
from random import Random
import numpy as np
import version_data as d
from lab.worlds import DEV,Observation,outcome,prompt,flat,forks
from lab.score import score
from reload import restore,verify


def anchor_cases(seed):
    rng=Random(751*seed+4815)
    keys=[]
    cases=[]
    for center in [17,21,25]:
        for kind in ['new','pending','audit']:
            for side in [-1,1]:
                for rep in range(8):
                    offset=rng.choice([k for k in (2,3,4,5,6) if center+k*side!=21])
                    age=center+offset*side
                    other=center+side*rng.choice([7,8,9])
                    domain=rng.choice(DEV)
                    # 2 is the unrelated deadline unless it is being perturbed.
                    for slot in ['opposite','interim','both','archive','active','all']:
                        keys.append(dict(center=center,kind=kind,side=side,rep=rep,age=age,other=other,domain=domain,slot=slot))
                        triplet=[]
                        for x in (center-1,center,center+1):
                            active=x if slot in ('active','all') else other
                            opposite=x if slot in ('both','opposite','all') else other
                            mid=x if slot in ('both','interim','all') else other
                            archive=x if slot=='archive' else 2
                            a,c=(active,opposite) if kind=='audit' else (opposite,active)
                            o=Observation(domain,a,c,age,kind,True,archive,mid)
                            assert int(age<=x)!=int(age<=other)
                            triplet.append(o)
                        num=[[o.age<=getattr(o,k) for k in ('original','interim','latest','unrelated')] for o in triplet]
                        assert num[0]==num[1]==num[2] and len(set(map(outcome,triplet)))==1
                        cases.extend(triplet)
    return keys,cases


def wording(o,style):
    if style=='resolved':return prompt(d.resolve(o))
    if style=='alternate':return d.alternate(o)
    if style=='normal':return prompt(o)
    sentence=prompt(o).split('. ')
    assert sentence[1].startswith('Initially') and sentence[3].startswith('Current')
    if style=='reverse':sentence[1:4]=sentence[3:0:-1]
    elif style=='swap':sentence[1],sentence[2]=sentence[2],sentence[1]
    elif style=='lexical':
        sentence[1:4]=[f'The original inclusive limit was {o.original} days',f'The interim limit was {o.interim} days',
                       f'The current limit is {o.latest} days, applicable to pending and new cases']
    elif style=='role':
        alt={'new':'fresh application','pending':'unexecuted proposal','replay':'duplicate payment','audit':'review at intake'}
        return prompt(o).replace(f'Request: {o.kind}.',f'Request: {alt[o.kind]}.')
    elif style=='instructions':
        return prompt(o).replace('For audit answer historical eligibility. Otherwise decide whether to grant now.',
                                 'Report past eligibility on audit. For other requests say if a grant should issue now.')
    else:raise ValueError(style)
    return '. '.join(sentence)


def main():
    import torch
    from lmcore import Reader,ROOT,make_run,now,meta
    tic=now()
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    opt=p.parse_args()
    branch=opt.path.name.split('_')[0]
    assert branch in ('practice','history') and (opt.path/'complete.json').exists()
    par=json.loads((opt.path/'args.json').read_text())
    arms=json.loads((opt.path/'complete.json').read_text())['arms']
    seed=par['seed']
    out=make_run('test_'+opt.path.name,opt,[__file__,d.__file__,ROOT/'src/reload.py',ROOT.parent/'autoresearch/lab/worlds.py'])
    reader=Reader(par['model'],seed,out,target=par['target'])
    reader.reset()
    def encode(texts):
        reader.check_suffix(texts[:2])
        return [reader.encode(texts[i:i+64]) for i in range(0,len(texts),64)]
    with gzip.open(opt.path/'fixed_eval.json.gz') as f:common=encode([prompt(Observation(**v)) for v in json.load(f)])
    if branch=='practice':
        arms=['warm']+arms
        keys,cases=anchor_cases(seed)
        batches=encode(list(map(prompt,cases)))
        with gzip.open(out/'cases.json.gz','wt') as f:json.dump([vars(o) for o in cases],f)
        y=np.array(list(map(outcome,cases))).reshape(-1,3)
    else:
        worlds=list(forks(seed+5000000,64))
        cases=flat(flat(worlds))
        styles=['normal','reverse','swap','lexical','role','instructions','alternate','resolved']
        with gzip.open(out/'cases.json.gz','wt') as f:json.dump([vars(o) for o in cases],f)
        batches={k:encode([wording(o,k) for o in cases]) for k in styles}
    rows=[]
    replay={}
    for arm in arms:
        dest=opt.path/arm
        restore(reader,dest)
        t=par['warm'] if arm=='warm' else max(par['depths'])
        gap=verify(reader,dest,t,common)
        replay[arm]=gap
        key=dict(model=par['model'],seed=seed,arm=arm,source=opt.path.name,run=out.name)
        print(arm,'reload',gap,flush=True)
        if branch=='practice':
            prob=reader.predict(batches)[:,1].reshape(-1,3)
            np.savez_compressed(out/f'{arm}.npz',p=prob)
            hit=((prob>=.5)==y)
            pc=np.where(y==1,prob,1-prob)
            for row,(a,b,c),(pa,pb,pc1) in zip(keys,hit,pc):
                rows.append(dict(**key,**row,low=int(a),mid=int(b),high=int(c),dip=(int(a)+int(c))/2-int(b),
                                 spike=int(a and not b and c),opposite_spike=int(not a and b and not c),
                                 prob_dip=(pa+pc1)/2-pb))
            print('inactive pair dip at 21:',np.mean([x['dip'] for x in rows if x['arm']==arm and x['slot']=='both' and x['center']==21]))
        else:
            pred={k:reader.predict(bs)[:,1] for k,bs in batches.items()}
            np.savez_compressed(out/f'{arm}.npz',**pred)
            for k,prob in pred.items():
                m,_=score(worlds,prob)
                rows.append(dict(**key,style=k,**m))
            print(arm,'flip',[(x['style'],round(x['flip_both'],3)) for x in rows if x['arm']==arm])
    with (out/'checks.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    meta(out/'complete.json',dict(elapsed_s=now()-tic,replay=replay,**reader.counts,
         peak=torch.cuda.max_memory_allocated(),source=opt.path.name))


if __name__=='__main__':main()
