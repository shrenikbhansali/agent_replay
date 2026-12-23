"""Direct response to conflicting suggestions from the published paired outcome arrays."""
import os,sys,sqlite3
from collections import defaultdict
from pathlib import Path
import numpy as np
from bxproof import ROOT,load,sha,freeze
from intervals1168 import Paired
import propose1205 as p
import probe1206 as e
import sqlbank1194 as spider
import birddraft1201 as bird
OUT=ROOT/'results/program/1206'
COLS=['copy_both','right_both','wrong_both','tracks','opposite']
def record(x,correct,copy):
    a=x[:,1,0]==1;b=x[:,2,0]==1
    both=x[:,1,copy]*x[:,2,copy]
    follows=(a!=b)&(a==correct[:,0])
    contrary=(a!=b)&(a!=correct[:,0])
    return np.stack([both,a&b,(~a)&(~b),follows,contrary],axis=1).astype(float)
def panel(corpus,data,source):
    d=data['corpora'][corpus]
    assert data['views']==['none','o37','qwen3']and data['columns'][0]=='success'
    groups=np.array(d['groups'])
    refs={v['model']:np.asarray(v['outcomes'])for v in d['proposals'].values()}
    correct=np.stack([refs[v][:,0]for v in data['views'][1:]],axis=1).astype(bool)
    disagree=correct[:,0]!=correct[:,1]
    assert int(disagree.sum())=={'spider':301,'bird':82}[corpus]
    valid=(refs['o37'][:,2]*refs['qwen3'][:,2]).astype(bool)
    _,goals=p.inputs(corpus)
    if corpus=='spider':
        assert sha(spider.ADVICE)==load(spider.INDEX)['files'][spider.ADVICE.name]
        advice=load(spider.ADVICE)
    else:
        assert sha(bird.ADVICE)==load(bird.MANIFEST)['sha']
        advice=load(bird.ADVICE)
    pairs=[[advice[m][z['id']]for m in ('o37','qwen3')]for z in goals]
    assert not any(a==b and q for (a,b),q in zip(pairs,disagree,strict=True))
    missing=np.array(['[no complete query]'in pair for pair in pairs])
    assert not np.any(valid&missing)
    table=defaultdict(dict)
    for row in d['runs'].values():
        m,k,side,dose,mode=row['args']
        yy=record(np.asarray(row['outcomes']),correct,data['columns'].index('copy'))
        assert np.all(yy[:,1:].sum(axis=1)==1)
        assert np.all(yy[disagree,0]<=yy[disagree,3])and not np.any(yy[missing,0])
        assert side not in table[m,mode,dose,k]
        table[m,mode,dose,k][side]=yy
    merged=defaultdict(dict)
    for (m,mode,dose,k),sides in table.items():
        assert set(sides)=={'L','R'}
        merged[m,mode,dose][k]=(sides['L']+sides['R'])/2
    subsets={}
    for tag,idx in [('all',disagree),('executable',disagree&valid),('nonmissing',disagree&~missing),
                    ('o37_right',disagree&correct[:,0]),('qwen3_right',disagree&correct[:,1])]:
        used=groups[idx].tolist()
        stats={};delta={};cache={}
        for (m,mode,dose),kmap in sorted(merged.items()):
            name='/'.join([m,mode,dose])
            ks=sorted(kmap);mat=np.stack([kmap[k][idx]for k in ks])
            def sampler(k):
                if k not in cache:cache[k]=Paired(used,k,1206)
                return cache[k]
            stats[name]=dict(seeds=ks,**{v:sampler(len(ks)).effect(mat[:,:,j])for j,v in enumerate(COLS)})
            base=merged.get((m,mode,'0'),{})
            common=sorted(set(ks)&set(base))
            if dose!='0'and common:
                contrast=np.stack([kmap[k][idx]-base[k][idx]for k in common])
                delta[name]=dict(seeds=common,**{v:sampler(len(common)).effect(contrast[:,:,j])for j,v in enumerate(COLS)})
            if tag in ('all','executable')and dose in ('0','298'):
                print(corpus,tag,len(used),name,np.round(100*mat.mean(axis=(0,1)),2),flush=True)
        subsets[tag]=dict(n=len(used),databases=len(set(used)),cells=stats,difference=delta)
    return dict(cases=len(goals),disagree=int(disagree.sum()),missing=int((missing&disagree).sum()),subsets=subsets)
def run(study):
    assert study.isidentifier()
    src=p.PAST.parent/(study+'.json')
    data=load(src)
    results={corpus:panel(corpus,data,src)for corpus in data['corpora']}
    files=[src,e.PLAN,Path(__file__),Path(p.__file__),spider.ADVICE,bird.ADVICE,Path(spider.__file__),
           Path(bird.__file__),ROOT/'src/bxproof.py',ROOT/'src/intervals1168.py']
    freeze(OUT/('sql_'+study+'.json'),dict(panels=results,columns=COLS,
               sources={str(f.relative_to(ROOT)):sha(f)for f in files}))
if __name__=='__main__':
    os.umask(0o077);run(sys.argv[1])
