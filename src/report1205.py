"""Evaluate held-out proponents against a forecast built on the two original Spider solvers."""
from pathlib import Path
import os,sys,sqlite3
import numpy as np
from bxproof import ROOT,load,sha,freeze,tasks,confirm
from intervals1168 import Paired
import reader1205 as u
from reader1205 import p,f,a,l,OUT,MODELS,CORPORA
from forecast1205 import RECIPIENTS
COLS=('success','tolerant','valid','copy','spoiled','corrected','tokens','truncated','copy_lost_solo')
PRED=('zero','constant','accuracy_only','conditional')
def ranks(v):
    x=np.asarray(v)
    return ((x[:,None]>x[None,:])+.5*(x[:,None]==x[None,:])).sum(axis=1)
def relate(x,y):
    x,y=map(np.asarray,(x,y))
    r,s=map(ranks,(x,y))
    return dict(slope=float(np.polyfit(x,y,1)[0])if np.ptp(x)>0 else None,
                rho=float(np.corrcoef(r,s)[0,1])if np.ptp(x)*np.ptp(y)>0 else None)
def fetch(tags,forecast):
    old=load(f.PAST);runs={};grid={};cache={};tokens={}
    for t in tasks(tags,'reader1205'):
        job=t['job'];node=OUT/job
        info,proof=confirm(OUT,t)
        corpus,m,k,side,dose=t['args']
        assert info['args']==t['args'] and info['pins']==u.sources(m)
        assert proof['model']==m and proof['gpu']=='h100'and proof['seed']==int(k)
        source=old['corpora'][corpus]
        ref,=[v for v in source['runs'].values()if v['args']==[m,k,side,dose,'cue']]
        assert (info['training'],info['state'],info['budget'],proof['device'])==(
               ref['inputs'],ref['state'],ref['budget'],ref['device'])
        solo=np.array(ref['outcomes'])[:,0,0]
        if m not in tokens:tokens[m]=l.c.get_tokenizer(m)
        tk=tokens[m];size=len(tk)
        if corpus not in cache:cache[corpus]=u.proposals(corpus)
        raw,scores=p.read_scores(node,info)
        by={}
        for adviser in MODELS:
            label=corpus+'_'+adviser
            output=a.read(node/(label+'.jsonl.gz'))
            text=[a.parse(tk,y,size)for y in output]
            cost=info['metrics'][label];assert p.hx(text)==cost['output']and len(text)==len(solo)
            assert cost['out']==sum(map(len,output))
            proposed=np.asarray(forecast['proposals'][adviser]['outcomes'][corpus])[:,0]
            values=[]
            for g,ids,v,draft,ok,alone in zip(raw[label],output,text,cache[corpus][adviser],proposed,solo,strict=True):
                success=int(g['success']);copy=v==draft and draft!='[no complete query]'
                if copy:assert success==ok
                values.append([success,int(g['tolerant']),int(g['valid']),int(copy),int(ok and not success),
                               int(success and not ok),len(ids),int(ids[-1]!=tk.eos_token_id),int(copy and alone and not ok)])
            y=np.asarray(values)
            assert y.shape==(len(solo),len(COLS))
            assert np.all(y[:,0]==proposed-y[:,4]+y[:,5])
            by[adviser]=values
            key=corpus,m,adviser
            g=grid.setdefault(key,{})
            assert (side,dose)not in g
            g[side,dose]=y
        runs[job]=dict(proof,state=info['state'],prior=ref['job'],outcomes=by,receipt=sha(node/'scores.json'))
    assert grid
    return old,grid,runs
def estimates(old,forecast,grid):
    panels={};cells={};macro={};errors={};samples={}
    for corpus in CORPORA:
        source=old['corpora'][corpus]
        panel=panels[corpus]=source['groups']
        sampler=Paired(panel,1,1205 if corpus=='spider'else 1206)
        for m in RECIPIENTS:
            changes=[];original=[];forecasts=[]
            if (corpus,m,MODELS[0])not in grid:continue
            for adviser in MODELS:
                key=corpus,m,adviser;name='/'.join(key)
                d=grid[key];assert set(d)=={(s,n)for s in ('L','R')for n in ('0','298')}
                y=[]
                for dose in ('0','298'):
                    y.append((d['L',dose]+d['R',dose])/2)
                delta=y[1]-y[0];changes.append(delta)
                group=forecast['proposals'][adviser]
                mask=np.asarray(group['outcomes'][corpus])[:,0].astype(bool)
                assert mask.shape==(len(panel),)
                base=forecast['predictions']['cells'][name]
                assert np.isclose(mask.mean()*100,base['accuracy'])
                original.append(base['accuracy']);forecasts.append(base)
                contrast={v:sampler.change(y[1][:,i],y[0][:,i],1 if v=='tokens'else 100)for i,v in enumerate(COLS)}
                zones={}
                for z,idx in [('correct',mask),('wrong',~mask)]:
                    zones[z]=dict(n=int(idx.sum()))
                    if idx.sum():
                        for col in ('success','copy'):
                            zones[z][col]=[100*float(g[idx,COLS.index(col)].mean()) for g in y]
                truth=contrast['success']['mean']
                cell=dict(proponent=base['accuracy'],changes=contrast,conditional=zones,
                    means=[q.mean(axis=0).tolist()for q in y],forecast={q:base[q]for q in PRED})
                cells[name]=cell
                assert np.isclose(truth,contrast['corrected']['mean']-contrast['spoiled']['mean'])
                print(name,'accuracy, effect, copy, forecast',
                      *[round(t,3)for t in (base['accuracy'],truth,contrast['copy']['mean'],base['conditional'])],flush=True)
            tag=corpus+'/'+m
            mean=np.mean(changes,axis=0)
            points=np.stack(changes)[:,:,0]
            pct=points.mean(axis=1)*100
            samples[tag]=(100*np.stack([sampler.dist(row)[0]for row in points],axis=1),pct,forecasts)
            macro[tag]=dict(change={v:sampler.effect(mean[:,j],1 if v=='tokens'else 100)for j,v in enumerate(COLS)},
                            association=relate(original,pct),copy_negative=int(sum(y[:,3].mean()<0 for y in changes)))
    # Same sampler across advisers and recipients for a corpus. Use independent draws for the two corpora.
    for subset in ['all',*CORPORA,*RECIPIENTS,*sorted(samples)]:
        group=[v for k,v in samples.items()if subset=='all'or subset==k or subset in k.split('/')]
        if not group:continue
        draws=np.concatenate([x[0]for x in group],axis=1)
        actual=np.concatenate([x[1]for x in group]);models=sum([x[2]for x in group],[])
        resid={q:np.abs(draws-np.array([v[q]for v in models])).mean(axis=1)for q in PRED}
        stats={}
        for q in PRED:
            pred=np.array([v[q]for v in models])
            stats[q]=dict(mae=float(np.abs(actual-pred).mean()),interval=np.percentile(resid[q],[2.5,97.5]).tolist(),
                          signs=int((np.sign(actual)==np.sign(pred)).sum()),n=len(models))
        stats['relative_to_constant']={q:dict(mean=stats[q]['mae']-stats['constant']['mae'],
               interval=np.percentile(resid[q]-resid['constant'],[2.5,97.5]).tolist())for q in PRED if q!='constant'}
        errors[subset]=stats
    print('equal MAE',len(cells),[round(errors['all'][q]['mae'],2)for q in PRED])
    return dict(groups=panels,comparisons=cells,macro=macro,errors=errors)
def analyze(name,tags):
    data=f.verified()
    old,grid,runs=fetch(tags,data)
    assert data['predictions']==f.table(data['proposals'],old)
    results=estimates(old,data,grid)
    if name=='first':assert len(results['comparisons'])==20 and len(runs)==16
    sources={str(x.relative_to(ROOT)):sha(x)for x in (Path(__file__),Path(u.__file__),f.TABLE,f.CHECK,
                    f.PAST,f.PLAN,ROOT/'src/intervals1168.py',ROOT/'src/bxproof.py')}
    freeze(OUT/(name+'.json'),dict(sources=sources,job=os.environ['SLURM_JOB_ID'],runs=runs,
                                   models=MODELS,columns=COLS,**results))
def test():
    assert np.isclose(relate([1,2,3,3],[2,1,0,0])['rho'],-1)
    old=load(f.PAST)
    for m in RECIPIENTS:
        for side in ('L','R'):
            for dose in (0,298):
                assert u.parent(m,119301,side,dose)[2] in (4096,5120)
    goals={k:p.inputs(k)[1]for k in CORPORA}
    assert all(len(goals[k])==len(old['corpora'][k]['groups'])for k in CORPORA)
    print('Original weights and population counts checked')
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test()
    else:analyze(sys.argv[1],sys.argv[2:])
