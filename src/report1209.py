"""The cross-corpus test of the registered within-update intervention."""
import sys,os,sqlite3
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import assess1209 as u
from assess1209 import e,hx,load,freeze,sha,ROOT,OUT,MODELS,PROPOSERS,tasks,step,l,a
from intervals1168 import Paired
SEEDS=(119301,119302,119303)
VIEWS=step.VIEWS
COLUMNS=('success','strict','tolerant','bag','sets','valid','copy','spoiled','corrected','tokens','truncated','limit')
PATTERNS=('copy_both','solve_both','fail_both','follow_grade','invert_grade')
def draft_stats():
    stamps=load(u.VERIFIED)
    bank=u.bank()
    panels={};offers={};detailed={};teaching={}
    for c in e.N:
        goals=e.public(c)['goals'];labels=sorted({g['db']for g in goals})
        panels[c]=dict(groups=[labels.index(g['db'])for g in goals])
        offers[c]={m:bank[m][c]for m in PROPOSERS}
    for t in tasks(stamps['tags'],'assess1209'):
        if t['args'][3]!='draft':continue
        info,meta,grades=u.verified(t);m=meta['model']
        assert meta==stamps['details'][m]
        detailed[m]=meta
        for c,panel in panels.items():
            key=c+'_none';rows=grades[key];drafts=offers[c][m]
            assert panel.setdefault('scorable',[int(x['scorable'])for x in rows])==[int(x['scorable'])for x in rows]
            for f in ('empty','order'):
                assert panel.setdefault(f,[int(x[f])for x in rows])==[int(x[f])for x in rows]
            assert m not in panel.setdefault('proposals',{})
            panel['proposals'][m]=dict(correct=[int(x['success'])for x in rows],valid=[int(x['valid'])for x in rows],
               missing=[int(z=='[no complete query]')for z in drafts],
               status=dict(Counter(x['status']for x in rows)),
               rates={k:float(np.mean([x[k]for x in rows]))for k in COLUMNS[:6]})
            teaching[c,m]=info['metrics'][key]['panel']['render']
    assert set(detailed)==set(PROPOSERS)
    return panels,offers,detailed,teaching
def collect(tags):
    panels,offers,advisers,render=draft_stats()
    cache={};fixed={};runs={};grid=defaultdict(dict)
    for t in tasks(tags,'assess1209'):
        job=t['job'];node=OUT/job
        env,m,seed,mode,dose=u.parse(t['args'])
        if mode=='draft':continue
        info,proof,grades=u.verified(t)
        if m not in cache:cache[m]=l.c.get_tokenizer(m)
        tokenizer=cache[m]
        def same(key,v):
            assert fixed.setdefault(key,v)==v,key
        same((m,'card'),proof['device'])
        same((m,seed,'init'),proof['weights']['before'])
        same((m,seed,mode,dose,'adapter'),proof['weights'])
        same((m,seed,mode,dose,'lessons'),proof['inputs'])
        if mode=='base':
            assert proof['inputs']is None and proof['weights']['before']==proof['weights']['after']
        else:
            ds=proof['inputs']
            assert proof['weights']['before']!=proof['weights']['after']
            for name in ('targets','instructions','order'):same((m,seed,name),ds[name])
            for name in ('prompts','stats','shown'):same((m,seed,mode,name),ds[name])
            assert ds['n_swaps']==dose and ds['stats']['steps']==192
        v0=panels[env];columns=[];flags={}
        retained=None
        for v in VIEWS:
            key=env+'_'+v;usage=info['metrics'][key];panel=usage['panel']
            assert panel['render']==render[env,m]
            same((key,m,'instructions'),usage['inputs'])
            same((key,m,'membership'),panel)
            seqs=a.read(node/(key+'.jsonl.gz'))
            assert len(seqs)==usage['n']and sum(map(len,seqs))==usage['out']
            ids=list(range(panel['n']))
            if panel['missing']:
                if retained is None:
                    retained={k:i for k,x,i,cost in u.batches(e.public(env),env,tokenizer,u.bank())}
                ids=retained[key]
            assert panel['retained']==hx(ids)
            out=[None]*panel['n'];length=[0]*len(out);trunc=[0]*len(out)
            for i,y in zip(ids,seqs,strict=True):
                out[i]=a.parse(tokenizer,y,len(tokenizer))
                length[i]=len(y);trunc[i]=int(y[-1]!=tokenizer.eos_token_id)
            assert hx(out)==usage['all_outputs']
            rows=grades[key];values=[]
            flags[v]=dict(Counter(x['status']for x in rows))
            for i,g in enumerate(rows):
                assert g['scorable']==v0['scorable'][i]and g['empty']==v0['empty'][i]
                success=int(g['success'])
                copy=lost=gain=0
                if v!='none':
                    offered=offers[env][v][i];good=v0['proposals'][v]['correct'][i]
                    copy=int(out[i]==offered and offered!='[no complete query]')
                    if copy:assert success==good
                    lost=good*(1-success);gain=(1-good)*success
                    assert success==good-lost+gain
                values.append([int(g[k])for k in COLUMNS[:6]]+[copy,lost,gain,length[i],trunc[i],int(g['status']=='limit')])
            columns.append(values)
        arr=np.stack(columns,axis=1)
        assert arr.shape==(e.N[env],len(VIEWS),len(COLUMNS))
        slot=grid[env,m,mode,dose]
        assert seed not in slot and job not in runs
        runs[job]=dict(proof,outcomes=arr.tolist(),flags=flags)
        slot[seed]=arr
    return panels,advisers,grid,runs
def enrollment(panel):
    props=panel['proposals']
    a,b=[props[m]for m in MODELS]
    gold=np.stack([np.asarray(p['correct'])for p in (a,b)],axis=1)
    different=gold[:,0]!=gold[:,1]
    missing=(np.asarray(a['missing'])+np.asarray(b['missing']))>0
    both_valid=(np.asarray(a['valid'])+np.asarray(b['valid']))==2
    mask=different&~missing
    return gold,dict(disagree=mask,executable=mask&both_valid),dict(single_correct=int(different.sum()),
                     missing=int((different&missing).sum()),eligible=int(mask.sum()),both_valid=int((mask&both_valid).sum()))
def patterns(x,mask,gold):
    a,b=x[:,mask,1,0],x[:,mask,2,0]
    copy=x[:,mask,1,6]*x[:,mask,2,6]
    follows=(a==gold[mask,0])&(b==gold[mask,1])
    inverts=(a!=gold[mask,0])&(b!=gold[mask,1])
    assert np.all(copy<=follows)
    win=a*b;fail=(1-a)*(1-b)
    assert np.all(win+fail+follows.astype(int)+inverts==1)
    return np.stack([copy,win,fail,follows,inverts],axis=2)
def leave_one(values,groups):
    a=[100*values[:,groups!=g].mean()for g in sorted(set(groups))]
    return [float(min(a)),float(max(a))]
def analyze(panel,grid,corpus):
    g=np.asarray(panel['groups']);gold,masks,eligibility=enrollment(panel)
    valid=np.asarray(panel['scorable'],bool)
    whole=np.full(len(g),True)
    cache={}
    def estimate(x,mask=whole,mult=100,sensitivity=False):
        k=len(x),mask.tobytes()
        if len(set(g[mask]))<2:
            return dict(mean=float(mult*x.mean())if x.size else None,interval=None,omit=None)
        if k not in cache:cache[k]=Paired(g[mask].tolist(),len(x),1209)
        fx=cache[k].effect(x,mult)
        if sensitivity:fx['omit']=leave_one(x,g[mask])
        return fx
    def overview(y):
        out={}
        for j,v in enumerate(VIEWS):
            entry={k:estimate(y[:,:,j,i],mult=1 if k=='tokens'else 100)for i,k in enumerate(COLUMNS)}
            entry['on_scorable']=estimate(y[:,valid,j,0],valid)
            entry['nonempty']=estimate(y[:,valid&~np.asarray(panel['empty'],bool),j,0],valid&~np.asarray(panel['empty'],bool))
            if j:
                mask=np.asarray(panel['proposals'][v]['correct'],bool)
                entry['given_right']=estimate(y[:,mask,j,0],mask)
                entry['given_wrong']=estimate(y[:,~mask,j,0],~mask)
            out[v]=entry
        return out
    def paired(y,ref=None):
        result={}
        for category,mask in masks.items():
            z=patterns(y,mask,gold)
            if ref is not None:z=z-patterns(ref,mask,gold)
            result[category]={v:estimate(z[:,:,i],mask,sensitivity=(i==0))for i,v in enumerate(PATTERNS)}
        return result
    def value(m,mode,n):
        subset=grid[corpus,m,mode,n]
        seeds=(SEEDS[0],)if mode=='base'else SEEDS
        assert set(subset)==set(seeds)
        return np.stack([subset[k]for k in seeds])
    changes={};levels={};primary={}
    for m in MODELS:
        levels[m]={};changes[m]={}
        for mode,n in (('base',0),('none',0),('one',0),('one',298),('both',0),('both',298)):
            y=value(m,mode,n)
            score=overview(y);rel={}
            for j,v in enumerate(PROPOSERS,1):
                direct=np.asarray(panel['proposals'][v]['correct'])
                rel[v]=dict(vs_plain=estimate(y[:,:,j,0]-direct),vs_solo=estimate(y[:,:,j,0]-y[:,:,0,0]))
            levels[m][mode+str(n)]=dict(measures=score,patterns=paired(y),performance=rel)
        for mode in ('one','both'):
            a0,a1=(value(m,mode,n)for n in (0,298))
            changes[m][mode]=dict(measures=overview(a1-a0),patterns=paired(a1,a0))
        primary[m]=changes[m]['both']['patterns']['disagree']['copy_both']
        mask=masks['disagree']
        delta=[patterns(value(m,mode,298),mask,gold)-patterns(value(m,mode,0),mask,gold)for mode in ('one','both')]
        changes[m]['interaction']=estimate((delta[0]-delta[1])[:,:,0],mask)
        print(corpus,m,primary[m]['mean'],primary[m]['interval'],flush=True)
    recipient=[(value(m,'both',298)-value(m,'both',0))[:,:,j,0]for m,j in (('qwen3',1),('o37',2))]
    performance=estimate(recipient[0]-recipient[1],sensitivity=True)
    return dict(eligibility=eligibility,levels=levels,changes=changes,primary=primary,recipient=performance)
def report(tags):
    plan=u.check_plan()
    assert plan['sources'][e.localpath(Path(__file__))]==sha(Path(__file__))
    panels,drafts,grid,runs=collect(tags)
    assert sorted(v['args']for v in [*runs.values(),*drafts.values()])==sorted(plan['arms'])
    terms={c:analyze(panels[c],grid,c)for c in e.N}
    joint=all(x['interval']is not None and x['interval'][1]<0 for value in terms.values()for x in value['primary'].values())
    print('joint',joint,flush=True)
    freeze(OUT/'registered.json',dict(registered=sha(u.REG),protocol=sha(PLAN),views=VIEWS,columns=COLUMNS,panels=panels,
           drafts=drafts,runs=runs,terms=terms,joint=joint,job=os.environ['SLURM_JOB_ID']))
def test():
    n=20;ids=np.arange(n)
    panel=dict(groups=list(map(int,ids//2)),scorable=[1]*n,empty=[0]*n,proposals={})
    for j,m in enumerate(PROPOSERS):
        panel['proposals'][m]=dict(valid=[1]*n,correct=((ids+j)%2).tolist(),missing=[0]*n)
    grid={}
    for c,m,k,rule,dose in u.arms():
        if c!='spider':continue
        y=np.zeros((n,4,len(COLUMNS)),int)
        for j,v in enumerate(PROPOSERS,1):
            y[:,j,0]=np.asarray(panel['proposals'][v]['correct']);y[:,j,6]=1
        if dose=='298':
            y[:,:3,6]=0
            y[:,:,0]=1 if m=='qwen3'else 0
        grid.setdefault((c,m,rule,int(dose)),{})[119300+int(k)]=y
    panel['proposals']['o37']['missing'][0]=1
    out=analyze(panel,grid,'spider')
    assert out['eligibility']['eligible']==19
    assert out['recipient']['mean']==100 and out['primary']['o37']['mean']==-100
    assert out['changes']['qwen3']['interaction']['mean']==0
    assert out['changes']['qwen3']['both']['patterns']['disagree']['solve_both']['mean']==100
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test()
    elif sys.argv[1]=='report':report(sys.argv[2:])
    else:raise ValueError(sys.argv[1])
