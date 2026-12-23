"""When an arbitrary solver label is the only difference between two active deployments."""
import sys,os,sqlite3
from pathlib import Path
from collections import defaultdict
import numpy as np
from bxproof import tasks,confirm
from intervals1168 import Paired
import source1212 as f
import report1208 as prior
from source1212 import OUT,PLAN,ROOT,load,sha,hx,freeze,l,a,b,p,CORPORA,ADVISERS,VIEWS,LETTERS
COLUMNS=['success','copy','valid','tokens','truncated']
DIFF=['text','success','copy','a_win','b_win']
def collect(tags):
    panels={};offers={};inputs={};fixed={};models={};runs={};grid=defaultdict(dict)
    data=b.resources()
    for c in CORPORA:
        _,offers[c],panels[c]=prior.resources(data,c)
    for t in tasks(tags,'source1212'):
        job=t['job'];node=OUT/job
        info,meta=confirm(OUT,t);args=t['args']
        m,seed,policy=f.parse(args)
        assert meta['gpu']=='h200'and info['args']==args and meta['seed']==seed and meta['model']==m
        assert info['pins']==f.pins(m)
        ds=info['training']
        def same(name,obj):
            assert fixed.setdefault((m,seed,name),obj)==obj
        same('training',ds['fixed']);same('device',meta['device']);same('init',info['state']['before'])
        assert ds['fixed']['copies']==1882 and ds['fixed']['steps']==384
        assert sorted(ds['by_label'])==([346,1536]if policy in LETTERS else[940,942])
        assert ds['by_label']==[1536,346]if policy=='A'else ds['by_label']==[346,1536]if policy=='B'else True
        if policy!='blank':
            same('prompts',ds['inputs']);same('stats',ds['stats'])
        if m not in models:models[m]=l.c.get_tokenizer(m)
        tk=models[m];size=len(tk)
        raw,_=p.read_scores(node,info)
        result={}
        for c in CORPORA:
            scores=[];diff=[]
            for view in VIEWS:
                key=c+'_'+view
                ys=a.read(node/(key+'.jsonl.gz'));text=[a.parse(tk,y,size)for y in ys]
                stats=info['metrics'][key]
                assert stats['inputs']==inputs.setdefault((m,key),stats['inputs'])
                assert hx(text)==stats['output']and sum(map(len,ys))==stats['out']
                assert [int(z['empty'])for z in raw[key]]==panels[c]['empty']
                good=np.array([v['success']for v in raw[key]],int)
                copied=np.zeros_like(good)
                if view!='none':
                    tag,helper=view.split('_')
                    programs=offers[c][helper]
                    copied=np.asarray([bool(v)and v!='[no complete query]'and v==answer
                        for v,answer in zip(programs,text,strict=True)],int)
                    target=np.asarray(panels[c]['correct'])[:,ADVISERS.index(helper)]
                    assert np.all((good==target)|(copied==0))
                    if tag=='A':old=text,good,copied
                    else:
                        x,y,z=old
                        change=np.array([s!=t for s,t in zip(x,text,strict=True)],int)
                        assert np.all((good==y)|(change==1)) and np.all((copied==z)|(change==1))
                        diff.append(np.stack([change,y!=good,z!=copied,y>good,y<good],axis=1))
                scores.append(np.stack([good,copied,[s['valid']for s in raw[key]],list(map(len,ys)),
                                        [seq[-1]!=tk.eos_token_id for seq in ys]],axis=1))
            y=np.stack(scores,axis=1);v=np.stack(diff,axis=1)
            assert y.shape==(len(panels[c]['groups']),7,len(COLUMNS))
            assert v.shape==(len(y),3,len(DIFF))
            assert seed not in grid[c,m,policy]
            grid[c,m,policy][seed]=(y,v)
            result[c]=dict(outcomes=y.tolist(),differences=v.tolist())
        assert size==len(tk)and job not in runs
        runs[job]=dict(meta,weights=info['state'],scores=sha(node/'scores.json'),
                       padded=load(node/'bill.json')['padded'],result=result)
    assert runs
    return panels,runs,grid
def analyze(panels,grid):
    summaries={};effects={};memo={}
    for c,m in sorted(set(k[:2]for k in grid)):
        parts={k[-1]:d for k,d in grid.items()if k[:2]==(c,m)}
        g=np.array(panels[c]['groups']);gold=np.array(panels[c]['correct'])
        disagreement=gold[:,0]!=gold[:,1];allq=np.ones(len(g),bool)
        def est(y,mask=allq,mult=100):
            assert y.ndim==2 and y.shape[1]==len(g)
            key=(c,len(y),mask.tobytes())
            if key not in memo:memo[key]=Paired(g[mask].tolist(),len(y),1212)
            return memo[key].effect(y[:,mask],mult)
        def by_label(y):
            sol={k:est(y[:,:,0,i],mult=1 if k=='tokens'else 100)for i,k in enumerate(COLUMNS)if k!='copy'}
            # S x N x 3 actual advisers x 2 fictitious labels x metrics
            v=y[:,:,1:].reshape(len(y),len(g),3,2,len(COLUMNS))
            return sol,v
        def metrics(y):
            ans={}
            for j,helper in enumerate((*ADVISERS,'average')):
                x=y[:,:,j]if j<3 else y.mean(axis=2)
                vals={k:est(x[:,:,i],mult=1 if k=='tokens'else 100)for i,k in enumerate(COLUMNS)}
                if j<3:
                    correct=gold[:,j]==1
                    vals['keeps_correct']=est(x[:,:,0],correct)
                    vals['recovers_errors']=est(x[:,:,0],~correct)
                ans[helper]=vals
            return ans
        def groups(y):
            return {label:{k:est((y[:,:,j]if j<3 else y.mean(axis=2))[:,:,i])for i,k in enumerate(DIFF)}
                    for j,label in enumerate((*ADVISERS,'average'))}
        def responsive(y):
            return y[:,:,0,:,1]*y[:,:,1,:,1]
        name=c+'/'+m
        for arm,d in sorted(parts.items()):
            seeds=sorted(d)
            x,z=[np.stack(t)for t in zip(*(d[k]for k in seeds),strict=True)]
            unaided,y=by_label(x);vec=responsive(y)
            gap=metrics(y[:,:,:,0]-y[:,:,:,1])
            summaries[name+'/'+arm]=dict(seeds=seeds,none=unaided,
                levels={lab:metrics(y[:,:,:,j])for j,lab in enumerate(LETTERS)},letter=gap,switched=groups(z),
                both={lab:est(vec[:,:,j],disagreement)for j,lab in enumerate(LETTERS)})
            print(name,arm,seeds,'A-B copy/success',
                  [round(gap['average'][k]['mean'],2)for k in ('copy','success')],flush=True)
        if 'A'not in parts or 'B'not in parts:continue
        seeds=sorted(set(parts['A'])&set(parts['B']))
        if not seeds:continue
        def stack(arm,ks):return by_label(np.stack([parts[arm][k][0]for k in ks]))[1]
        x=stack('A',seeds);y=stack('B',seeds)
        treated=(x[:,:,:,0]+y[:,:,:,1])/2
        control=(x[:,:,:,1]+y[:,:,:,0])/2
        delta=treated-control
        a0,b0=responsive(x),responsive(y)
        both=(a0[:,:,0]-a0[:,:,1]+b0[:,:,1]-b0[:,:,0])/2
        letterA=x[:,:,:,0]-y[:,:,:,0];letterB=y[:,:,:,1]-x[:,:,:,1]
        assert np.allclose(delta,(letterA+letterB)/2)
        result=dict(seeds=seeds,role=metrics(delta),keep=metrics(treated),revise=metrics(control),
                    same_A=metrics(letterA),same_B=metrics(letterB),both=est(both,disagreement),
                    gemma_minus_olmo=est(delta[:,:,2,0]-delta[:,:,0,0]))
        for arm in ('balanced','blank'):
            if arm not in parts:continue
            keys=sorted(set(seeds)&set(parts[arm]))
            if not keys:continue
            idx=[seeds.index(k)for k in keys]
            placebo=stack(arm,keys)
            sign=(placebo[:,:,:,0,1]-placebo[:,:,:,1,1]).mean(axis=2)
            role=delta[idx,:,:,1].mean(axis=2)
            use=Paired(g.tolist(),len(keys),1212)
            def ci(r,p):
                return np.percentile(100*(r-np.abs(p)),[2.5,97.5]).tolist()
            sample,fixed0=use.dist(role);other,fixed1=use.dist(sign)
            result[arm]=dict(seeds=keys,letter=use.effect(sign),role=use.effect(role),
                excess=dict(mean=float(100*(role.mean()-abs(sign.mean()))),
                            interval=ci(sample,other),fixed_seeds=ci(fixed0,fixed1)))
        effects[name]=result
        print(name,'role',result['role']['average']['copy'],result['gemma_minus_olmo'],flush=True)
    return summaries,effects
def test():
    n=24;g=list(range(n))
    gold=np.tile(np.array([[1,0,1],[0,1,0]]),(n//2,1))
    panels={'toy':dict(groups=g,correct=gold)}
    grid={}
    for tag in ['A','B','balanced']:
        x=np.zeros((n,7,len(COLUMNS)),int)
        if tag!='balanced':x[:,1+LETTERS.index(tag)::2,1]=1
        x[:,1::2,0]=1
        grid['toy','model',tag]={1:(x,np.zeros((n,3,len(DIFF))))}
    summaries,effects=analyze(panels,grid)
    assert summaries['toy/model/A']['letter']['average']['copy']['mean']==100
    d=effects['toy/model']
    assert d['role']['average']['copy']['mean']==d['both']['mean']==100
    assert d['role']['average']['success']['mean']==0
    assert d['balanced']['excess']['mean']==100
def report(name,tags):
    panels,runs,grid=collect(tags)
    summaries,effects=analyze(panels,grid)
    paths=[Path(__file__),Path(f.__file__),Path(prior.__file__),PLAN,
           ROOT/'src/report1200.py',ROOT/'src/bxproof.py',ROOT/'src/intervals1168.py']
    freeze(OUT/(name+'.json'),dict(runs=runs,panels=panels,cells=summaries,effects=effects,
           views=VIEWS,labels=LETTERS,advisers=ADVISERS,columns=COLUMNS,diff=DIFF,job=os.environ['SLURM_JOB_ID'],
           sources={str(z.relative_to(ROOT)):sha(z)for z in paths}))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test()
    else:report(sys.argv[1],sys.argv[2:])
