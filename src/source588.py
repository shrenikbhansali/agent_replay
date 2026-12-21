"""Verify and align all 27 assignments before evaluating any source contrast."""
import sqlite3,os,time,collections,itertools,sys,math
import placement584 as game
import forecast587 as fc
import score581 as previous
from placement584 import ROOT,Path,sha,hx,put,load,board,frame,grid,core,deploy,panel,t,json,interface,BUNDLES,data,practice
from audit514 import write
import numpy as np
OUT=ROOT/'results/program/588'
CODES=tuple(w+k for w in data.STATES for k in fc.HM)
MET=('win','at12','reward','actions','queries','valid','legal','calls','model_legal','automated','case_actions','lookups',
     'native','tokens','decode','invalid','truncated')
SEED=10588
def verified(m,fit):
    d,files,mark=practice.checked(practice.options(m),fit)
    loc=game.OUT/m/fit
    locks={};index={};used={};wall=[]
    arms={}
    for path in sorted(loc.glob('*/graded.json')):
        z=load(path)
        for v in z['files']:
            assert v in CODES and v not in arms
            arms[v]=path
    assert set(arms)==set(CODES),sorted(set(CODES)-set(arms))
    for path in sorted(set(arms.values())):
        z=load(path);job=z['job']
        # The training seed is derived by config. Check the complete receipt including that seed below.
        a=game.config(*(z['args'][k]for k in ('m','train','w','h','group')))
        assert vars(a)==z['args']and m==a.m and a.train==fit and game.destination(a)==path.parent
        stamp=game.ref(a,job)
        assert sha(game.folder(a,job)/'complete.json')==z['receipt'] and stamp['training']==mark
        assert set(z['files'])=={a.w+a.h+v for v in a.group}
        assert job not in locks
        locks[job]=sha(path)
        for p in stamp['timing']:wall.append(dict(job=job,**p))
        for p in stamp['meters']:
            tag=p['cell'];u=p['bundle']
            assert tag in z['files']and (tag,u)not in used
            used[tag,u]=(p['weight'],p['program'],p['memory'])
            assert p['weight']==(files[str(u)+a.w]if a.w!='0'else None)
        for k,ck in z['files'].items():
            leaf=path.parent/(k+'.json')
            assert sha(leaf)==ck
            part=load(leaf)
            index[k]={v['case']:v for v in part}
            assert len(part)==len(index[k])==512
    assert len(used)==len(wall)==8*27
    return index,used,dict(training=mark,locks=locks),wall
def align(doc,pack,forecasts,index,used):
    keys=[];membership=[];exposure=[];ids=[]
    for u in BUNDLES:
        s,hist=fc.targets(doc,pack,u)
        for j,k in enumerate(s['test']):
            case=hx(k);pred=forecasts[case];z=doc['entries'][case]
            group='target'if j<28 else'other'
            assert pred['population']==group and pred['bundle']==u and pred['mission']==z['goal']
            assert pred['matched']==[v for v in 'DC'if z['goal']in set(map(hx,hist[v]))]
            assert case not in pack[str(u)]['public']
            keys.append(k);membership.append(group);exposure.append(''.join(pred['matched']));ids.append(case)
    assert len(set(keys))==len(keys)==len(forecasts)==512 and set(forecasts)==set(ids)
    stamps={};examples={};repeated=[]
    for tag in CODES:
        w,h,m=tag;v=index[tag]
        assert set(ids)==set(v)
        for k,case in zip(keys,ids):
            r=v[case];u=forecasts[case]['bundle']
            assert r['case']==case and (r['level'],r['seed'])==k and r['bundle']==u and r['mission']==forecasts[case]['mission']
            assert stamps.setdefault(case,r['initial'])==r['initial']
            assert r['calls']==r['steps']-r['automated'] and 0<=r['model_legal']<=r['calls']
            assert h!='0'or r['case_actions']==r['automated']
            assert m!='0'or not (r['lookups']or r['case_actions'])
            previous.standard(r)
        for u in BUNDLES:
            ref=examples.setdefault((u,*used[tag,u]),tag)
            if ref==tag:continue
            a=index[ref]
            block=[k for k in ids if forecasts[k]['bundle']==u]
            repeated.append(dict(bundle=u,cell=tag,same=ref,n=len(block),
               different=sum(v[k]['transcript']!=a[k]['transcript']for k in block),win_change=sum(v[k]['win']!=a[k]['win']for k in block)))
    return keys,ids,np.array(membership),np.array(exposure),repeated
def convert(x):return np.asarray([float(x[f])for f in MET])
def control(v):
    tbl,dig=previous.control(v)
    ext={k:dict(x,legal=x['queries'],model_legal=0,invalid=0,transcript=hx(x['commands']),first_cmd=hx(x['commands'][0]))for k,x in tbl.items()}
    assert all(x['valid']==x['actions']for x in ext.values())
    return ext,dig
def groups(u,levels):
    unique=sorted(set(u));families=sorted(set(levels));count=len(unique)
    indicators=np.array([u==v for v in unique],float)
    rng=np.random.default_rng(SEED)
    samples=rng.multinomial(count,[1/count]*count,10000)
    # Resample complete bundles; sizes can change for the exact-text exclusions.
    denom=samples@indicators.sum(1)
    omit=np.array([levels!=f for f in families],float)
    assert count>=2 and len(families)>=2
    return indicators,samples/denom[:,None],omit/omit.sum(1)[:,None]
def estimate(series,u,levels,metrics):
    assert series and u.shape==levels.shape
    m=np.stack(list(series.values()),1)
    n=len(u)
    assert m.shape==(n,len(series),len(metrics))
    block=m.reshape(n,-1);avg=block.mean(0)
    indicators,draw,leave=groups(u,levels)
    summed=indicators@block
    by=summed/indicators.sum(1)[:,None]
    boot=draw@summed
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    without=leave@block
    stats=dict(estimate=avg,lo=lo,hi=hi,exclude_min=without.min(0),exclude_max=without.max(0),
        positive=(by>1e-12).sum(0),negative=(by< -1e-12).sum(0),bundle_min=by.min(0),bundle_max=by.max(0))
    rows=[]
    for j,(label,metric)in enumerate(itertools.product(series,metrics)):
        rows.append(dict(contrast=label,metric=metric,n=n,**{k:v[j]for k,v in stats.items()}))
    return rows
def contrasts(x):
    out={}
    for hm in fc.HM:out['D'+hm+'-C'+hm]=x['D'+hm]-x['C'+hm]
    for s in 'DC':
        a=s*3
        for v in ['000','0'+s*2,s+'00',s+'0'+s,s*2+'0']:
            out[a+'-'+v]=x[a]-x[v]
        for v in (s+'00','0'+s+'0','00'+s,'0'+s*2):
            out[v+'-000']=x[v]-x['000']
    for a,b in [('DDD','CCC'),('0DD','0CC'),('0D0','0C0'),('00D','00C')]:
        out[a+'-'+b]=x[a]-x[b]
    for a in ('DDD','CCC','000'):
        for b in ('T','R'):out[a+'-'+b]=x[a]-x[b]
    def dw(z):return x['D'+z]-x['C'+z]
    for z in fc.HM[1:]:out['shift_'+z]=dw(z)-dw('00')
    for s in 'DC':out['triple_'+s]=out['shift_'+s*2]-out['shift_'+s+'0']-out['shift_0'+s]
    assert np.allclose(out['shift_DD'],out['DDD-CDD']-out['D00-C00'])
    return out
def slices(group,seen):
    for g in ('target','other'):
        yield g,group==g
        yield g+'_novel',(group==g)&(seen=='')
def paired(pop,view,ids,index):
    out=[]
    for key in view:
        if '-'not in key:continue
        a,b=key.split('-')
        t=index[a];r=index[b]
        x=np.array([t[k]['win']for k in ids]);y=np.array([r[k]['win']for k in ids])
        assert np.array_equal(view[key][:,0],x-y)
        out.append(dict(group=pop,contrast=key,n=len(ids),gain=int(sum(x>y)),loss=int(sum(y>x)),both=int(sum(x*y)),
                 different=sum(t[k]['transcript']!=r[k]['transcript']for k in ids),
                 first_changed=sum(t[k]['first_cmd']!=r[k]['first_cmd']for k in ids)))
    return out
def summary(z):
    avg=dict(zip(MET,z.mean(0)))
    assert avg['queries']>0
    return dict(n=len(z),wins=int(z[:,0].sum()),**avg,public_valid=(avg['valid']-avg['queries'])/avg['queries'],
          legal_rate=avg['legal']/avg['queries'],generated_legal=avg['model_legal']/avg['calls']if avg['calls']else'')
def study(index,ids,us,levels,group,seen):
    means=[];est=[];flips=[];parts=[];local=[]
    X={a:np.stack([convert(z[k])for k in ids])for a,z in index.items()}
    for name,ix in slices(group,seen):
        x={v:a[ix]for v,a in X.items()};u=us[ix];l=levels[ix]
        for v,z in x.items():means.append(dict(group=name,arm=v,**summary(z)))
        stats=contrasts(x)
        flips.extend(paired(name,stats,np.array(ids)[ix],index))
        est.extend(dict(group=name,**v)for v in estimate(stats,u,l,MET))
        for key,labels in [('bundle',u),('level',l)]:
            for v in sorted(set(labels)):
                sel=labels==v
                for a,z in x.items():parts.append(dict(group=name,axis=key,value=v,arm=a,**summary(z[sel])))
                for c,z in stats.items():
                    local.append(dict(group=name,axis=key,value=v,contrast=c,n=int(sel.sum()),**dict(zip(MET,z[sel].mean(0)))))
    return X,dict(summary=means,contrasts=est,disagreement=flips,sections=parts,conditional=local)

def routing(X,forecasts,ids,us,levels,group,seen):
    means=[];est=[];local=[];agreement=[]
    for name,ix in slices(group,seen):
        chosen=[forecasts[k]['values']for k in np.array(ids)[ix]];u=us[ix];l=levels[ix]
        outcomes={};contr={};sw=[]
        for v in fc.HM:
            d,c=X['D'+v][ix],X['C'+v][ix]
            instr=np.asarray([z['00']['choice']=='D'for z in chosen])
            gate=np.asarray([z[v]['choice']=='D'for z in chosen])
            if v=='00':assert np.array_equal(instr,gate)
            chance=np.array([gate[u==j].mean()for j in u])
            values=dict(adapt=np.where(gate[:,None],d,c),text=np.where(instr[:,None],d,c),
                 D=d,C=c,random=chance[:,None]*d+(1-chance[:,None])*c)
            outcomes[v]=values
            a=values['adapt'];b=values['text']
            high=np.maximum(d[:,0],c[:,0])
            n=int(ix.sum())
            m=dict(group=name,state=v,n=n,d_count=int(gate.sum()),text_d=int(instr.sum()),
                switches=int((instr!=gate).sum()),gains=int((a[:,0]>b[:,0]).sum()),losses=int((a[:,0]<b[:,0]).sum()),
                ceiling=high.mean(),best_fixed=max(d[:,0].mean(),c[:,0].mean()))
            means.append(dict(**m,**{k:y[:,0].mean()for k,y in values.items()}))
            for k,y in values.items():
                if k!='adapt':contr[v+'_adapt-'+k]=a-y
                local.append(dict(group=name,state=v,axis='all',label='all',policy=k,n=n,**dict(zip(MET,y.mean(0)))))
                for axis,labels in (('bundle',u),('level',l)):
                    for tag in sorted(set(labels)):
                        y0=y[labels==tag]
                        local.append(dict(group=name,state=v,axis=axis,label=tag,policy=k,n=len(y0),**dict(zip(MET,y0.mean(0)))))
            if v!='00':sw.append(m)
        for k in ('text','D','C','random'):
            array=np.mean([contr[v+'_adapt-'+k]for v in fc.HM if v!='00'],axis=0)
            contr['active_adapt-'+k]=array
        for k in ('adapt','text','D','C','random'):
            a=np.mean([outcomes[v][k]for v in fc.HM if v!='00'],axis=0)
            for axis,labels in (('all',np.zeros(len(u),int)),('level',l),('bundle',u)):
                for tag in sorted(set(labels)):
                    z=a[labels==tag]
                    local.append(dict(group=name,state='active',axis=axis,label=tag,policy=k,n=len(z),**dict(zip(MET,z.mean(0)))))
        est.extend(dict(group=name,**v)for v in estimate(contr,u,l,MET))
        prior=[r for r in means if r['group']==name and r['state']!='00']
        fields=('n','d_count','text_d','switches','gains','losses','ceiling','best_fixed','adapt','text','D','C','random')
        assert len(prior)==8
        means.append(dict(group=name,state='active',**{k:np.mean([v[k]for v in prior])for k in fields}))
        for fam in sorted(set(l)):
            fit=l==fam
            score={v:np.mean([z[v]['score']for z,keep in zip(chosen,fit)if keep])for v in ('00','DD')}
            actual={v:np.mean((outcomes[v]['D']-outcomes[v]['C'])[fit,0])for v in ('00','DD')}
            flag=lambda d:int(d['00']*d['DD']<0)
            agreement.append(dict(group=name,level=fam,n=int(fit.sum()),forecast_00=score['00'],forecast_DD=score['DD'],
                observed_00=actual['00'],observed_DD=actual['DD'],predicts_reversal=flag(score),observed_reversal=flag(actual),
                both_correct=int(all(actual[z]*score[z]>0 for z in score))))
    return dict(routing=means,comparison=est,decisions=local,rank=agreement)
def verify():
    rng=np.random.default_rng(SEED)
    n=224;u=np.repeat(np.arange(8),28);t0=np.tile(np.repeat(np.arange(7),4),8)
    table={v:rng.normal(size=(n,len(MET)))for v in (*CODES,'T','R')}
    for tag in table:table[tag][:,0]=(table[tag][:,0]>0).astype(float)
    tests=contrasts(table)
    m=estimate(tests,u,t0,MET)
    for y in m:
        x=tests[y['contrast']][:,MET.index(y['metric'])]
        leave=[x[t0!=k].mean()for k in range(7)]
        assert np.allclose([y['estimate'],y['exclude_min'],y['exclude_max']],[x.mean(),min(leave),max(leave)])
    x=tests['shift_DD'][:,0].reshape(8,28).mean(1)
    w=rng.multinomial(8,np.full(8,1/8),10000)
    row=next(z for z in m if z['contrast']=='shift_DD'and z['metric']=='win')
    w=np.random.default_rng(SEED).multinomial(8,np.full(8,1/8),10000)
    assert np.allclose(np.quantile((w@x)/8,[.025,.975]),[row['lo'],row['hi']])
    assert np.allclose(x.mean(),row['estimate'])
def run(m,train):
    start=time.monotonic();verify()
    with interface.session():
        doc,pack=data.access()
        forecasts=fc.origin()
        index,used,seals,timing=verified(m,train)
        keys,ids,group,seen,repeat=align(doc,pack,forecasts,index,used)
        for k in ('T','R'):index[k],seals[k]=control(k)
        us=np.array([forecasts[k]['bundle']for k in ids]);levels=np.array([k[0]for k in keys])
        X,outputs=study(index,ids,us,levels,group,seen)
        outputs.update(routing(X,forecasts,ids,us,levels,group,seen))
        outputs['timing']=timing;outputs['duplicate']=repeat
        out=OUT/m/train;out.mkdir(parents=True,exist_ok=False)
        checks={k:write(out/(k+'.csv'),v)for k,v in outputs.items()}
        sources=[Path(__file__),ROOT/'src/audit514.py',Path(previous.__file__),fc.RECEIPT,data.LOCK,fc.DOC,data.DOC]
        print('done',put(out/'verified.json',dict(job=os.environ['SLURM_JOB_ID'],inputs=seals,outputs=checks,
              pins={p.name:sha(p)for p in sources},seconds=time.monotonic()-start)))
        for v in outputs['contrasts']+outputs['comparison']:
            if v['group']=='target'and v['metric']=='win'and v['contrast']in ('shift_DD','D00-C00','DDD-CDD','DDD-CCC','DDD-000','active_adapt-text'):
                print(v['contrast'],*(round(100*v[k],2)for k in ('estimate','lo','hi','exclude_min','exclude_max')))
def test(m):
    verify()
    with interface.session():
        doc,pack=data.access()
        forecasts=fc.origin()
        tc,lock=control('T')
        rc,dig=control('R')
        ids=list(forecasts);labels=[doc['entries'][k]for k in ids]
        X={k0:np.stack([convert((tc if k0[0]=='D' or k0=='T'else rc)[k])for k in ids])for k0 in (*CODES,'T','R')}
        g=np.array([forecasts[k]['population']for k in ids]);e=np.array([''.join(forecasts[k]['matched'])for k in ids])
        u=np.array([forecasts[k]['bundle']for k in ids]);l=np.array([z['level']for z in labels])
        s=routing(X,forecasts,ids,u,l,g,e)
        a=next(r for r in s['routing']if r['group']=='target'and r['state']=='active')
        b=next(v for v in s['comparison']if v['group']=='target'and v['contrast']=='active_adapt-text'and v['metric']=='win')
        assert abs(b['estimate']-(a['gains']-a['losses'])/a['n'])<1e-10
        assert abs(a['adapt']-a['text']-b['estimate'])<1e-10
        print('verified estimates',m,len(s['decisions']),len(s['comparison']))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test('fixtures')
    else:run(*sys.argv[1:])
