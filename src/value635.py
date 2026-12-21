"""Blind routing with previously measured branches. Each prompt is rederived and matched exactly."""
import sqlite3,sys,os,collections,math
import dispatch634 as selector
import score630 as course
from score630 import ROOT,Path,hx,sha,put,load,write,trend,np,choose,data,sim,lib
from audit514 import sheet
OUT=ROOT/'results/program/635'
FIELDS=('win','steps','at15','joint','routine','inputs','outputs','call_count','shows')
def inputs(a,loc):
    frozen=selector.verified()
    proof=sha(selector.LOCK)
    args=sim.config(a.m,a.src,a.decoder,loc)
    info,paths,refs=sim.checked(args)
    expected=course.OUT/a.m/a.src/a.decoder/loc
    ready=load(expected/'checked.json')
    assert ready['refs']['rollout']==refs
    assert ready['code'][Path(course.__file__).name]==sha(Path(course.__file__))
    rows=expected/'cases.csv'
    assert sha(rows)==ready['files']['cases']
    seen={(x['case'],x['tag']):x for x in sheet(rows)}
    samples={}
    for k,w in frozen.items():
        assert w==selector.score(int(k))
        panel=w['choices']
        for key,locked in panel.items():
            for label,z in locked['routes'].items():
                tag=z['tag'];u=info['routes'][tag][key]
                assert z['prompt']==u
                row=seen[key,tag];choice=info['trials'][tag][key]
                game=paths[choice];msg=info['msgs'][u]
                assert game['case']==key and game['win']==int(row['win'])and game['steps']==int(row['steps'])
                assert int(row['inputs'])==msg['inputs']and int(row['outputs'])==msg['outputs']
                if label=='show':assert locked['visible']==info['examples'][tag][key]
                vec=[int(row[f])for f in FIELDS[:-2]]+[1,int(label in ('show','diverse'))]
                samples[k,key,label]=vec
    return frozen,samples,seen,dict(rollout=refs,decision=proof,prior=sha(expected/'checked.json'))
def run(m,src,decoder,loc='fixed'):
    a=choose.config(m,src,decoder)
    plans,lookup,rows,links=inputs(a,loc)
    keys=[x['key']for x in choose.public()]
    base={k:rows[k,'000J0']for k in keys}
    labels=['original','full','show','diverse']
    groups={}
    for g,roles in [('all','EAB'),('early','E'),('later','AB'),('A','A'),('B','B')]:
        idx=[i for i,q in enumerate(keys)if base[q]['role']in roles]
        rooms=[int(base[keys[i]]['room'])for i in idx]
        groups[g]=(idx,trend.plan(rooms,course.SEED),len(set(rooms)))
    summary=[];effects=[];choices=[]
    for k,decisions in plans.items():
        selected=decisions['choices']
        arms={v:np.array([lookup[k,key,v]for key in keys],float)for v in labels}
        diff=[];cost={}
        for name in ('first','any','vote','words'):
            select=np.array([selected[u]['gates'][name]for u in keys])
            assert set(select)<=set((0,1))
            for policy,other in [('retain','original'),('full','full')]:
                tag=name+'_'+policy;sham=tag+'_random'
                routed=[selected[u]['chosen'][name][policy]for u in keys]
                arms[tag]=np.array([lookup[k,u,y]for u,y in zip(keys,routed)],float)
                assert np.array_equal(arms[tag],np.where(select[:,None],arms['show'],arms[other]))
                rate=select.mean()
                arms[sham]=arms['show']*rate+arms[other]*(1-rate)
                assert abs(arms[tag][:,-1].sum()-arms[sham][:,-1].sum())<1e-7
                for y in [*labels,sham]:diff.append((tag,y))
                for i,key in enumerate(keys):
                    choices.append(dict(k=k,case=key,role=base[key]['role'],policy=tag,arm=routed[i],
                         prompt=selected[key]['routes'][routed[i]]['prompt'],win=int(arms[tag][i,0])))
            diff.append((name+'_retain',name+'_full'))
        diff.extend([('show','full'),('full','original'),('first_retain','words_retain')])
        assert len(set(diff))==len(diff)
        for g,(idx,(weight,drop),rooms)in groups.items():
            for label,arr in arms.items():
                stats=dict(zip(FIELDS,map(float,arr[idx].sum(0))))
                summary.append(dict(k=k,group=g,n=len(idx),rooms=rooms,arm=label,**stats))
            contrast=np.stack([arms[x][idx,0]-arms[y][idx,0]for x,y in diff],axis=1)
            lo,hi=np.quantile(weight@contrast,[.025,.975],axis=0);leave=drop@contrast
            for i,(x,y)in enumerate(diff):
                delta=contrast[:,i]
                effects.append(dict(k=k,group=g,left=x,right=y,estimate=delta.mean(),lo=lo[i],hi=hi[i],minimum=leave[:,i].min(),
                    maximum=leave[:,i].max(),up=int((delta>1e-9).sum()),down=int((delta< -1e-9).sum())))
    out=OUT/a.m/a.src/a.decoder/loc
    out.mkdir(exist_ok=False,parents=True)
    files={k:write(out/(k+'.csv'),v)for k,v in dict(summary=summary,effects=effects,choices=choices).items()}
    print('verified',put(out/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],args=sys.argv[1:],refs=links,files=files,
       code={p.name:sha(p)for p in map(Path,(__file__,course.__file__,selector.__file__,trend.__file__))})))
    for r in summary:
        if r['k']=='8'and r['group']=='all'and r['arm']in ('original','show','full','diverse','first_retain','first_full','first_retain_random'):
            print(r['arm'],r['win'],r['steps'],r['inputs'])
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
