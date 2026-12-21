"""Exploratory factorial analysis of the frozen SQL panels. No selection refit or generation."""
from panel439 import parent,labels,GREEDY,HERE
from repsummary import read,sha,records,SEEDS,dump,write
import numpy as np,itertools
from pathlib import Path
from collections import defaultdict

def run(s,g):
    shared,diff,_=labels(g)
    ans={};ids=None;files={}
    for k in SEEDS:
        p=parent(s,k,g)
        f=read(p/'scores.json')['files']
        assert all(sha(p/q)==v for q,v in f.items())
        files[str(k)]=sha(p/'scores.json')
        a=read(p/'public.json');b=read(p/'sealed.json')['fp']
        rows=records(p/'cases.csv')
        order=[(v['uid'],v['db']) for v in rows]
        if ids is None:ids=order
        assert ids==order and [u for u,d in ids]==a['dev'] and len(rows)==1244
        for j,name in enumerate(a['keys']):
            y=np.array([int(r[name]) for r in rows])
            fp=np.array([b[u][j][0] if b[u][j] else '' for u,d in ids],object)
            assert np.all(y<=(fp!=''))
            assert np.array_equal(fp!='',[a['obs'][u]['eq'][0][j]>=0 for u,d in ids])
            ans[k,name]=(y,fp)
    def cell(k,l,v,w,h):
        Y,F=[np.array(z) for z in zip(ans[k,v+'.'+h[0]],ans[l,w+'.'+h[1]],ans[l,w+'.'+h[2]])]
        good=F!=''
        votes=((F[:,None,:]==F[None,:,:])&good[:,None,:]).sum(1)
        chosen=Y[votes.argmax(0),np.arange(len(rows))]
        if k==l and v==w:
            assert np.array_equal(chosen,[int(r[v+'_'+h+'_vote']) for r in panels[k]])
        return np.stack([Y.mean(0),Y.max(0),chosen,good.max(0),good.min(0)])
    panels={k:records(parent(s,k,g)/'cases.csv') for k in SEEDS}
    sums=defaultdict(list)
    for k,l in itertools.product(SEEDS,repeat=2):
        Z={}
        for vw in ('DD','MM') if k==l else ('DD','MM','DM','MD'):
            for name,group in [('shared',shared),('split',diff)]:
                a=np.stack([cell(k,l,*vw,h) for h in group])
                Z[vw,name]=(a.mean(0),a[:,3,:].min(0),a[:,4,:].min(0))
            assert np.allclose(Z[vw,'shared'][0][0],Z[vw,'split'][0][0])
        possible=np.minimum.reduce([t[1] for t in Z.values()])
        valid=np.minimum.reduce([t[2] for t in Z.values()])
        block='one' if k==l else 'two'
        sums[block+'_possible'].append(possible)
        sums[block+'_valid'].append(valid)
        def add(tag,z):
            for h,v in zip(('single','reach','vote','any','all'),z):
                sums[tag+'_'+h].append(v)
                if h in ('reach','vote'):
                    sums[tag+'_possible_'+h].append(v*possible)
                    sums[tag+'_valid_'+h].append(v*valid)
        def gap(vw):return Z[vw,'split'][0]-Z[vw,'shared'][0]
        if k==l:
            for vw in ['DD','MM']:add(vw,gap(vw))
            add('oneInteraction',gap('MM')-gap('DD'))
        else:
            for name in ('shared','split'):
                same=(Z['DD',name][0]+Z['MM',name][0])/2
                mixed=(Z['DM',name][0]+Z['MD',name][0])/2
                add('same_'+name,same);add('mixed_'+name,mixed)
                add('weight_'+name,mixed-same)
            add('twoInteraction',(gap('DM')+gap('MD')-gap('DD')-gap('MM'))/2)
    A={k:np.mean(v,axis=0) for k,v in sums.items()}
    d=HERE/'cross458'
    d.mkdir(exist_ok=True)
    tag=s+'_'+g
    B=dump(d,tag,np.array([z for u,z in ids]),np.ones(len(ids),bool),A)
    known={r['contrast']:float(r['mean']) for r in records(HERE/f'pooled_{s}'/'all.csv')}
    for code,h in zip(('DD','MM','oneInteraction'),('D','M','M-D')):
        for col,n in [('reach','union'),('vote','vote')]:
            assert np.isclose(B[code+'_'+col]['mean'],known[f'{g}_different-shared_{h}_{n}'])
    for t in ['one_possible','one_valid','oneInteraction_reach','oneInteraction_any','oneInteraction_possible_reach','oneInteraction_valid_reach','oneInteraction_vote','weight_shared_reach','weight_split_reach','twoInteraction_reach','twoInteraction_vote']:
        print(tag,t,*[round(100*B[t][h],3) for h in ('mean','low','high')])
    write(d/(tag+'.json'),dict(files=files,code=sha(Path(__file__)),csv=sha(d/(tag+'.csv'))))
if __name__=='__main__':
    for s in ['7','1']:
        for g in GREEDY:run(s,g)
