"""Pairing effects within updates, from deployments evaluated at identical weights."""
import os,sys,sqlite3
from pathlib import Path
from collections import defaultdict
import numpy as np
from bxproof import tasks,confirm
from intervals1168 import Paired
import step1208 as u
import report1200 as old
from step1208 import a,l,p,load,OUT,PLAN,ROOT,freeze,sha,hx,CORPORA,VIEWS
COLUMNS=('success','tolerant','valid','copy','spoiled','corrected','tokens','truncated','copy_lost_solo')
PATTERNS=('copy_both','solve_both','fail_both','follow_grade','invert_grade')
def resources(data,corpus):
    ref=u.unseen.f.verified()
    past=load(p.PAST)['corpora'][corpus]
    _,pub,offers=u.messages(corpus,data)
    goals,known,correct,empty,_=old.base(corpus)
    assert goals==pub
    for m in ('o37','qwen3'):
        assert [known[m][g['id']]for g in goals]==offers[m]
        assert np.array_equal(correct[m],past['correct'][m])
    gold=np.stack([correct['o37'],correct['qwen3'],np.asarray(ref['proposals']['gemma412']['outcomes'][corpus])[:,0]],axis=1)
    original=[next(x['outcomes']for x in past['proposals'].values()if x['model']==m)for m in ('o37','qwen3')]
    exe=np.stack([np.asarray(x)[:,2]for x in original],axis=1).min(axis=1)
    assert np.array_equal(np.stack([np.asarray(x)[:,0]for x in original],axis=1),gold[:,:2])
    dbs=sorted({g['db']for g in pub});ids=[dbs.index(g['db'])for g in pub]
    different=gold[:,0]!=gold[:,1]
    missing=np.array([[not x or x=='[no complete query]'for x in offers[m]]for m in ('o37','qwen3')])
    assert not missing[:,different].any()
    assert all(offers['o37'][i]!=offers['qwen3'][i]for i in np.where(different)[0])
    assert different.sum()==(301 if corpus=='spider'else 82)
    result=dict(groups=ids,empty=list(map(int,empty)),correct=gold.astype(int).tolist(),valid_pair=exe.astype(int).tolist())
    return pub,offers,result
def extract(node,tk,info,raw,corpus,offers,meta,cache,m):
    answers=[];blind=None
    for j,view in enumerate(VIEWS):
        key=corpus+'_'+view
        ys=a.read(node/(key+'.jsonl.gz'));out=[a.parse(tk,v,len(tk))for v in ys]
        cost=info['metrics'][key]
        assert cost['inputs']==cache.setdefault((m,key),cost['inputs'])
        assert hx(out)==cost['output']and sum(map(len,ys))==cost['out']
        assert [int(z['empty'])for z in raw[key]]==meta['empty']
        wins=np.asarray([int(g['success'])for g in raw[key]])
        if not j:blind=wins
        rows=[]
        for i,(ids,res,score)in enumerate(zip(ys,out,raw[key],strict=True)):
            flag=wrong=corrected=lost=0
            if j:
                draft=offers[view][i];ok=meta['correct'][i][j-1]
                flag=int(bool(draft)and res==draft and draft!='[no complete query]')
                if flag:assert wins[i]==ok
                wrong=ok*(1-wins[i]);corrected=(1-ok)*wins[i];lost=flag*(1-ok)*blind[i]
                assert ok-wrong+corrected==wins[i]
            rows.append([wins[i],score['tolerant'],score['valid'],flag,wrong,corrected,len(ids),
                         int(ids[-1]!=tk.eos_token_id),lost])
        answers.append(np.asarray(rows,dtype=int))
    z=np.stack(answers,axis=1)
    assert z.shape==(len(meta['groups']),len(VIEWS),len(COLUMNS))
    return z
def collect(tags):
    inputs={};seen={};panels={};proposals={};runs={};models={};grid=defaultdict(dict)
    data=u.b.resources()
    for corpus in CORPORA:
        _,proposals[corpus],panels[corpus]=resources(data,corpus)
    for t in tasks(tags,'step1208'):
        job=t['job'];node=OUT/job
        info,meta=confirm(OUT,t)
        m,seed,mode,dose=u.args_for(t['args'])
        assert meta['gpu']=='h200'and m==meta['model']and info['args']==t['args']and seed==meta['seed']
        assert u.pins(m)==info['pins']
        if m not in models:models[m]=l.c.get_tokenizer(m)
        tk=models[m]
        def fixed(key,v):
            assert v==seen.setdefault((m,seed,key),v),key
        fixed('device',meta['device']);fixed('before',info['state']['before'])
        ds=info['training'];padded=None
        if mode!='base':
            assert ds['stats']['n']==1536 and ds['stats']['steps']==192
            assert ds['n_swaps']==dose and ds['copies']==(768-dose)*{'none':0,'one':1,'both':2}[mode]
            assert ds['shown']==768*{'none':0,'one':1,'both':2}[mode]
            for name in ('targets','order','instructions','long','max_answer'):fixed(name,ds[name])
            for name in ('stats','prompts','shown'):fixed((mode,name),ds[name])
            fixed(('selection',dose),ds['selection'])
            assert info['state']['before']!=info['state']['after']
            padded=load(node/'bill.json')['padded']
        else:assert ds is None and info['state']['before']==info['state']['after']
        raw,_=p.read_scores(node,info)
        fitted={}
        for c in CORPORA:
            outcome=extract(node,tk,info,raw,c,proposals[c],panels[c],inputs,m)
            part=grid[c,m,mode,dose]
            assert seed not in part
            part[seed]=outcome
            fitted[c]=outcome.tolist()
        assert job not in runs
        runs[job]=dict(meta,weights=info['state'],outcomes=fitted,padded=padded,proof=sha(node/'scores.json'))
    assert runs
    return panels,grid,runs
def patterns(arr,gold,mask):
    # Only include requests on which exactly one of the first two proponents succeeded.
    a=arr[:,mask,1,:];b=arr[:,mask,2,:]
    x=a[:,:,0];y=b[:,:,0]
    both=a[:,:,3]*b[:,:,3];solve=x*y;fail=(1-x)*(1-y)
    follow=(x==gold[mask,0])&(y==gold[mask,1])
    invert=(x!=gold[mask,0])&(y!=gold[mask,1])
    assert np.all(follow.astype(int)+invert+solve+fail==1)and np.all(both<=follow)
    return np.stack([both,solve,fail,follow,invert],axis=-1).astype(float)
def analyze(panels,grid):
    memo={};cells={};effects={}
    def stats(c,key,arr,prior=None):
        g=np.asarray(panels[c]['groups']);truth=np.asarray(panels[c]['correct'])
        def ci(mask):
            k=(c,len(arr),mask.tobytes())
            if k not in memo:memo[k]=Paired(g[mask].tolist(),len(arr),1208)
            return memo[k]
        allrows=np.ones(len(g),dtype=bool)
        sampler=ci(allrows);resp=arr if prior is None else arr-prior
        metrics={}
        for j,view in enumerate(VIEWS):
            cols=resp[:,:,j,:]
            unit={v:sampler.effect(cols[:,:,i],1 if v=='tokens'else 100)for i,v in enumerate(COLUMNS)}
            if j:
                for value in (0,1):
                    mask=truth[:,j-1]==value
                    unit['wrong'if not value else'correct']=dict(n=int(mask.sum()),
                        **{k:ci(mask).effect(cols[:,mask,i])for k,i in (('success',0),('copy',3))})
                if prior is None:
                    unit['vs_adviser']=sampler.effect(cols[:,:,0]-truth[:,j-1])
                    unit['vs_solo']=sampler.effect(cols[:,:,0]-resp[:,:,0,0])
                assert np.isclose(unit['success']['mean'],(100*truth[:,j-1].mean()if prior is None else 0)
                                  +unit['corrected']['mean']-unit['spoiled']['mean'])
            metrics[view]=unit
        discord=truth[:,0]!=truth[:,1]
        for label,mask in [('disagree',discord),('executable',discord&np.asarray(panels[c]['valid_pair'],bool))]:
            delta=patterns(arr,truth,mask)
            if prior is not None:delta-=patterns(prior,truth,mask)
            metrics[label]=dict(n=int(mask.sum()),**{v:ci(mask).effect(delta[:,:,j])for j,v in enumerate(PATTERNS)})
        return metrics
    for (c,m,mode,n),runs in sorted(grid.items()):
        name='/'.join((c,m,mode,str(n)))
        seeds=sorted(runs);arr=np.stack([runs[i]for i in seeds])
        cells[name]=dict(seeds=seeds,**stats(c,name,arr))
        print(name,[round(cells[name][v]['success']['mean'],2)for v in VIEWS],
              round(cells[name]['disagree']['copy_both']['mean'],2),flush=True)
        refs=[]
        if n:refs.append((mode,0))
        if mode in ('both','one'):refs.append(('none',0))
        if mode!='base':refs.append(('base',0))
        if mode=='one':refs.append(('both',n))
        for ref in refs:
            other=grid.get((c,m,*ref),{})
            if not other:continue
            common=seeds if ref[0]=='base'else sorted(set(runs)&set(other))
            if not common:continue
            y=np.stack([runs[s]for s in common])
            z=np.stack([other[119301 if ref[0]=='base'else s]for s in common])
            effects[name+'_vs_'+ref[0]+str(ref[1])]=dict(seeds=common,**stats(c,name,y,z))
    interactions={}
    for c,m in sorted({k[:2]for k in grid}):
        rows=[grid.get((c,m,mode,n),{})for mode in ('one','both')for n in (298,0)]
        seeds=sorted(set.intersection(*[set(g)for g in rows]))
        if not seeds:continue
        x,y,z,w=[np.stack([r[k]for k in seeds])for r in rows]
        t=np.asarray(panels[c]['correct']);mask=t[:,0]!=t[:,1]
        sampler=Paired(np.asarray(panels[c]['groups'])[mask].tolist(),len(seeds),1208)
        a,b,f,g=[patterns(item,t,mask)for item in (x,y,z,w)]
        interactions[c+'/'+m]=dict(seeds=seeds,
           **{v:sampler.effect((a-b-f+g)[:,:,j])for j,v in enumerate(PATTERNS)})
    return cells,effects,interactions
def report(name,tags):
    panels,grid,runs=collect(tags)
    cells,changes,interactions=analyze(panels,grid)
    files=[Path(__file__),Path(u.__file__),Path(old.__file__),PLAN,ROOT/'src/bxproof.py',ROOT/'src/intervals1168.py']
    freeze(OUT/(name+'.json'),dict(panels=panels,runs=runs,cells=cells,changes=changes,interactions=interactions,
           views=VIEWS,columns=COLUMNS,job=os.environ['SLURM_JOB_ID'],
           sources={str(k.relative_to(ROOT)):sha(k)for k in files}))
def test():
    data=u.b.resources()
    for c in CORPORA:
        goals,offers,panel=resources(data,c)
        y=np.zeros((1,len(goals),4,len(COLUMNS)),dtype=int)
        y[:,:,1:,0]=np.asarray(panel['correct']);y[:,:,1:,3]=1
        z=y.copy();z[:,:,1:,3]=0
        grid={(c,'demo',mode,n):{119301:rows[0]}for mode in ('both','one')for n,rows in ((0,y),(298,z if mode=='both'else y))}
        cells,changes,interactions=analyze({c:panel},grid)
        assert interactions[c+'/demo']['copy_both']['mean']==100
        assert cells[c+'/demo/both/0']['disagree']['copy_both']['mean']==100
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test()
    else:report(sys.argv[1],sys.argv[2:])
