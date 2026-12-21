"""Paired deployment contrasts under native stopping and paid public actions. No policy updates."""
import sqlite3,sys,os,collections
import transfer579 as probe
from transfer579 import board,ROOT,Path,sha,hx,put,load,frame
from trend564 import plan,write
import numpy as np
OUT=ROOT/'results/program/581'
UNSUP={'BlockedUnlockPickup','UnlockToUnlock','KeyCorridorS6R3','UnlockPickupDist'}
METRICS=('win','at12','reward','calls','queries','actions','valid','steps','native','automated','case_actions','lookups','tokens','decode','truncated')
def standard(g):
    assert g['actions']==g['queries']*2 and g['queries']<=25
    assert g['valid']>=g['queries']and g['valid']<=g['actions']
    assert int(g['reward']>0)==g['win']and g['at12']==int(g['win']and g['queries']<=12)
    assert g['steps']==g['queries']and g['steps']==g['calls']+g['automated']
    assert 0<=g['case_actions']<=g['lookups']<=g['steps']
    return [float(g[f])for f in METRICS]
def control(rule):
    d=board.OUT/rule;seal=load(d/'verified.json');tag=load(d/'played.json')
    assert tag['pins']==board.pins()and seal['source']==sha(d/'played.json')and tag['actions']==sha(d/'commands.json')
    out={}
    for k,y in load(d/'commands.json').items():
        n=y['queries'];assert k==y['case']and n==len(y['commands'])
        out[k]=dict(y,at12=int(y['win']and n<=12),steps=n,calls=0,automated=n,case_actions=0,lookups=0,tokens=0,decode=0)
    return out,sha(d/'verified.json')
def verified(m,kind,key):
    v,mode=key
    leaf=probe.OUT/m/kind/key
    stamp=load(leaf/'graded.json')
    job=stamp['job'];cfg=stamp['config']
    a=probe.config(m,kind,v,cfg['wjob'],mode)
    assert vars(a)==cfg and probe.dest(a)==leaf
    assert stamp['file']==sha(leaf/'stats.json') and stamp['proof']==sha(probe.loc(a,job)/'complete.json')
    proof=probe.ref(a,job)
    assert len(proof['meters'])==8
    data=load(leaf/'stats.json');idx={x['case']:x for x in data}
    assert len(data)==len(idx)==896
    if mode=='P':assert all(not (x['automated']or x['lookups']or x['case_actions']or x['rule_slots'])for x in data)
    return idx,sha(leaf/'graded.json')
def groups(doc):
    part=collections.defaultdict(list)
    for u in frame.BUNDLES:
        for name in ('source','target','conventional','other','all','dependent'):
            part[name].extend(frame.stream(doc,u,name))
    part['unsupported']=[k for k in part['all']if k[0].split('-')[1]in UNSUP]
    assert len(part['unsupported'])==128
    part['rewritten']=[k for k in part['all']if doc['entries'][hx(k)]['goal']!=doc['entries'][hx(k)]['wrapper']]
    assert len(part['rewritten'])==68
    assert all(len(items)==len(set(items))for items in part.values())
    return part
def row(v):
    d=dict(zip(METRICS,v))
    return dict(**d,valid_action_fraction=d['valid']/d['actions'],valid_substantive_fraction=(d['valid']-d['queries'])/d['queries'])
def block(scores,groups):
    for g in sorted(set(groups)):
        ids=[i for i,tag in enumerate(groups)if tag==g]
        yield g,len(ids),scores[ids].mean(0)
def assess(X,keys,name,pairs,idx):
    y=np.array([k[1]for k in keys]);t=[k[0]for k in keys]
    w,_=plan(y.tolist(),80581+idx)
    w2,leave=plan(t,90581+idx)
    diff=[];discord=[]
    contrasts={}
    for a,b in pairs:
        contrasts[a+'-'+b]=X[a]-X[b]
        for sel in ('win','at12'):
            k=METRICS.index(sel);v=contrasts[a+'-'+b][:,k]
            discord.append(dict(group=name,contrast=a+'-'+b,metric=sel,n=len(keys),gain=int(sum(v>0)),
                           loss=int(sum(v<0)),both=int(sum(X[a][:,k]*X[b][:,k]))))
    if 'GD'in X:
        for a,b in [('G','U'),('G','0'),('U','0')]:
            contrasts[a+'D-'+b+'D-('+a+'P-'+b+'P)']=X[a+'D']-X[b+'D']-X[a+'P']+X[b+'P']
    # All effects use one paired draw of the same seeds, with a whole-level sensitivity.
    vals=np.stack(list(contrasts.values()),1)
    shape=vals.shape[1:];columns=vals.reshape(len(keys),-1)
    means=vals.mean(0)
    lo,hi=np.quantile(w@columns,[.025,.975],axis=0).reshape((2,*shape))
    lt,ht=np.quantile(w2@columns,[.025,.975],axis=0).reshape((2,*shape))
    deletes=(leave@columns).reshape((-1,*shape))
    for i,tag in enumerate(contrasts):
        for j,f in enumerate(METRICS):
            diff.append(dict(group=name,contrast=tag,n=len(keys),metric=f,estimate=means[i,j],lo=lo[i,j],hi=hi[i,j],
                 level_lo=lt[i,j],level_hi=ht[i,j],drop_min=deletes[:,i,j].min(),drop_max=deletes[:,i,j].max()))
    return diff,discord
def run(m,kind):
    assert kind in ('check','demo','own')
    board.parser.prepare()
    doc=frame.checked()
    tables={};proofs={}
    for key in ('T','R'):tables[key],proofs[key]=control(key)
    pairs=[('T','R')]
    if kind!='check':
        for a in '0UG':
            for b in 'DP':
                k=a+b
                tables[k],proofs[k]=verified(m,'warm'if a=='0'else kind,('-'if a=='0'else a)+b)
        for s in 'DP':
            pairs+=[(a+s,b+s)for a,b in [('G','U'),('G','0'),('U','0')]]
            pairs+=[(a+s,b)for a in '0UG'for b in ('T','R')]
        pairs+=[(a+'D',a+'P')for a in '0UG']
    parts=groups(doc);sealed=set(doc['entries'])
    for key,tab in tables.items():
        assert set(tab)==sealed
        for k,z in tab.items():
            entry=doc['entries'][k]
            assert z['mission']==entry['goal']and z['rewritten']==int(entry['goal']!=entry['wrapper'])
            if 'seed'in z:assert z['seed']==entry['idx']and z['level']==entry['level']and z['bundle']==(z['seed']-31000)//4
    summaries=[];by=[];effects=[];flips=[]
    for j,(name,keys)in enumerate(parts.items()):
        X={a:np.array([standard(tab[hx(k)])for k in keys])for a,tab in tables.items()}
        for arm,vals in X.items():
            summaries.append(dict(group=name,arm=arm,n=len(keys),wins=int(vals[:,0].sum()),**row(vals.mean(0))))
            for axis,labels in [('bundle',[(i-31000)//4 for t,i in keys]),('level',[t for t,i in keys])]:
                for label,n,v in block(vals,labels):
                    by.append(dict(group=name,axis=axis,label=label,arm=arm,n=n,**row(v)))
        d,f=assess(X,keys,name,pairs,j)
        effects.extend(d);flips.extend(f)
    parent=OUT/m/kind;parent.mkdir(parents=True,exist_ok=False)
    files={k:write(parent/(k+'.csv'),v)for k,v in dict(summary=summaries,sections=by,effects=effects,discordance=flips).items()}
    sources=[Path(__file__),ROOT/'src/trend564.py',ROOT/'src/audit514.py',frame.ENROLL,probe.DOC]
    print('finish',put(parent/'verified.json',dict(m=m,kind=kind,inputs=proofs,files=files,
                  code={x.name:sha(x)for x in sources},job=os.environ['SLURM_JOB_ID'])))
    for x in summaries:
        if x['group']=='all':print(x['arm'],x['wins'],round(100*x['win'],2),round(x['calls'],2))
    for x in effects:
        if x['group']=='all'and x['metric']=='win'and x['contrast']in ('GD-UD','UD-0D','GD-0D','GD-UD-(GP-UP)'):
            print(x['contrast'],*(round(x[k]*100,2)for k in ('estimate','lo','hi')))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
