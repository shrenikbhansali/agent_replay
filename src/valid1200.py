"""Stratify the draft experiment by errors known before fitting the recipient."""
import os,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from bxproof import ROOT,sha,freeze,load
from intervals1168 import Paired
OUT=ROOT/'results/program/1200'
def describe(src,corpus):
    x=src['corpora'][corpus]
    assert src['views']==['none','o37','qwen3']
    cols=src['columns']
    groups=np.array(x['groups']);n=len(groups)
    pool=defaultdict(dict)
    proposals={v['model']:np.asarray(v['outcomes'])for v in x['proposals'].values()}
    for j,row in x['runs'].items():
        m,k,side,target,mode=row['args']
        y=np.asarray(row['outcomes'])
        assert y.shape==(n,3,len(cols))
        cell=pool[m,int(target),mode,int(k)]
        assert side not in cell
        cell[side]=y
    pairs=defaultdict(dict)
    for (m,d,mode,k),sides in pool.items():
        assert sorted(sides)==['L','R']
        pairs[m,d,mode][k]=(sides['L']+sides['R'])/2
    out={}
    for idx,v in enumerate(src['views'][1:],1):
        correct,tol,valid=proposals[v][:,:3].astype(bool).T
        assert correct.tolist()==x['correct'][v]and not np.any(correct&~valid)
        empty=np.array(x['empty'],dtype=bool)
        other=proposals[{'o37':'qwen3','qwen3':'o37'}[v]][:,0].astype(bool)
        groupset={'all':np.ones(n,dtype=bool),'correct':correct,'invalid':~valid,
                  'executable_wrong':valid&~correct,'exec_wrong_strict':valid&~correct&~tol&~empty,
                  'executable_wrong_other_correct':valid&~correct&other,
                  'correct_other_wrong':correct&~other,'both_wrong':~correct&~other}
        for name,selection in groupset.items():
            selected=int(selection.sum())
            if not selected:continue
            db=groups[selection].tolist()
            cohorts=len(set(db));cache={}
            values={};differences={}
            for (m,d,mode),records in sorted(pairs.items()):
                key='/'.join([m,mode,str(d)])
                seeds=sorted(records)
                z=np.stack([records[k]for k in seeds])[:,selection,:,:]
                data={'success':z[:,:,idx,cols.index('success')],'solo':z[:,:,0,cols.index('success')],
                      'copy':z[:,:,idx,cols.index('copy')],'valid':z[:,:,idx,cols.index('valid')]}
                data['gain']=data['success']-data['solo']
                values[key]=dict(seeds=seeds,means={name:100*t.mean()for name,t in data.items()})
                if d==0 or (m,0,mode)not in pairs:continue
                base=pairs[m,0,mode]
                match=sorted(set(seeds)&set(base))
                if not match:continue
                if len(match)not in cache and cohorts>=2:cache[len(match)]=Paired(db,len(match),1200)
                a=np.stack([records[k]-base[k]for k in match])[:,selection,:,:]
                fields={'success':a[:,:,idx,0],'solo':a[:,:,0,0],'copy':a[:,:,idx,cols.index('copy')]}
                fields['gain']=fields['success']-fields['solo']
                diff=dict(seeds=match)
                for stat,delta in fields.items():
                    diff[stat]=cache[len(match)].effect(delta)if cohorts>=2 else {'mean':100*float(delta.mean())}
                differences[key]=diff
                if d==298 and name in ('executable_wrong','invalid','correct','all'):
                    s=diff['success']
                    print(corpus,key,v,name,selected,'success',round(values[key]['means']['success'],2),
                          'change',*[round(t,2)for t in (s['mean'],*s.get('interval',[]))],flush=True)
            out[v+'/'+name]=dict(n=selected,databases=cohorts,cells=values,difference=differences)
    return out
def run(source):
    assert source.isidentifier()
    path=OUT/(source+'.json');data=load(path)
    result={corpus:describe(data,corpus)for corpus in data['corpora']}
    sources={str(p.relative_to(ROOT)):sha(p)for p in (path,Path(__file__),ROOT/'src/intervals1168.py',ROOT/'src/bxproof.py')}
    freeze(OUT/(source+'_valid.json'),dict(sources=sources,strata=result))
if __name__=='__main__':
    os.umask(0o077)
    run(sys.argv[1])
