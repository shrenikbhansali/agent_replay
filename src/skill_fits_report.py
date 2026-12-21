"""Study 231. Keep the scene as the resampling unit even for the paired diagnostic."""
import sys
from skill_folds import *
from skill_cross import cross_modes,diagnostics,assay
ARMS=(*modes,*cross_modes,'binary')
def getfit(s,m,adapters=True):
    files=list((ROOT/'runs').glob(f'skills_fit_{m}_{s}_*/complete.json'))
    assert len(files)==1,(s,m,files)
    c=load(files[0]);d=files[0].parent
    assert c['source']==sha(source(s,m))and c['seed']==s and c['model']==m
    assert c['zero']==sha(d/'base.npy')and c['diff']<.25 and set(c['history'])==set(ARMS)
    assert c['history']['separate']['train']==c['history']['replay']['train']
    z={'base':np.load(d/'base.npy').mean(0).astype(float)}
    assert np.max(abs(z['base']-prior(m)))<.25
    for a in ARMS:
        h=c['history'][a]
        assert h['counts']['steps']==40 and h['available']>0 and h['sha']==sha(d/(a+'.npy'))
        if adapters:assert h['adapter']==sha(d/a/'adapter_model.safetensors')
        z[a]=np.load(d/(a+'.npy')).mean(0).astype(float)
        assert z[a].shape==(T,L) and np.isfinite(z[a]).all()
    return z,c

def compressed(dd,seed):
    key=np.array([new_target(s,seed)for s in names])
    rows=np.concatenate([p for _,p in dd])
    blocks=np.repeat(np.arange(len(dd)),[len(p)for _,p in dd])
    g,h,a,b=rows.T
    def index(sel):
        j=blocks[sel]
        cnt=np.bincount(j,minlength=len(dd))
        k=np.where(cnt>0)[0]
        return j,k,cnt[k]
    selectors=[('any',slice(None)),('both',key[g]&key[h]),('one',key[g]^key[h]),('neither',~key[g]&~key[h])]
    seg=[(kind,sel,*index(sel))for kind,sel in selectors]
    def score(z):
        x=z[g,a]-z[g,b];y=z[h,b]-z[h,a]
        sx=(x>0)*1.+.5*(x==0)
        sy=(y>0)*1.+.5*(y==0)
        cols=dict(acc=.5*(sx+sy),both=np.where((x==0)&(y==0),0,sx*sy),
            margin=((x+y)>0)*1.+.5*((x+y)==0),strict=(x>0)&(y>0))
        out={}
        for kind,sel,j,k,cnt in seg:
            vals={c:np.bincount(j,weights=v[sel],minlength=len(dd))[k]/cnt for c,v in cols.items()}
            for t,i in enumerate(k):
                out.setdefault(dd[i][0].index,{}).update({kind+'_'+c:v[t]for c,v in vals.items()})
                out[dd[i][0].index][kind+'_n']=int(cnt[t])
        return out
    return score
KIND=('any','both','one','neither')
DKEY=tuple(k+'_'+c for k in KIND for c in ('acc','both','margin','strict','n'))
BASE=('success','first','cost')
MEAS=(*BASE,*[k for k in DKEY if not k.endswith('_n')])
def records(s,m,u):
    tr,te=partition(u,s)
    z,c=getfit(s,m)
    log=read_traces(source(s,m))
    assert len(log)==c['traces']and log==interact(tr,prior(m),s)
    pos,seen=memory(log)
    counts=table(pos,seen)
    z.update({'joint_'+a:counts+norm(v-v.mean(0,keepdims=True))for a,v in list(z.items())})
    z['count']=counts
    z['busy']=np.log((1+pos.sum(0,keepdims=True))/(1+seen))
    z['count_task']=table(*memory(log,'task'))
    dd=list(diagnostics(te))
    score=compressed(dd,s)
    for a,v in z.items():
        dy=score(v)
        if a=='base':
            for r in assay(dd,v,s):
                w=dy[r['index']]
                assert w[r['kind']+'_n']==r['squares']
                assert all(abs(w[r['kind']+'_'+kk]-r[kk])<1e-12 for kk in ['acc','both','margin','strict'])
        for r,e in zip(te,interact(te,v,s)):
            di=dy.get(r.index,{})
            yield dict(seed=s,model=m,arm=a,scene=r.scene,index=r.index,goal=r.task.name,
                held=int(new_target(r.task.name,s)),success=int(e.success),first=int(e.trace[0].hit),cost=e.cost,
                **{q:di.get(q,np.nan)for q in DKEY})
def avg(x,w=None):
    x=np.asarray(x)
    if w is None:w=np.ones(x.shape[0])
    finite=np.isfinite(x)
    return np.divide(w@np.where(finite,x,0.),w@finite,out=np.full_like(w@x,np.nan,dtype=float),where=(w@finite)>0)
def report(m):
    u=rooms()[512:]
    data=[]
    for s in SEEDS:
        data.extend(records(s,m,u))
        print('scored',m,s,len(data),flush=True)
    dumpcsv(DST/f'fits_games_{m}.csv',data)
    assert sorted([r['index']for r in data if r['arm']=='base'])==[r.index for r in u]
    print('valid pairs',sum(int(r['any_n']) for r in data if r['arm']=='base' and np.isfinite(r['any_n'])))
    per,macro,pair=[],[],[]
    for part in ('full','held','assigned'):
        segment=[r for r in data if part=='full'or r['held']==int(part=='held')]
        arms=list(dict.fromkeys(r['arm']for r in segment))
        scenes=sorted(set(r['scene']for r in segment))
        se={r['scene']:r['seed']for r in segment}
        order=np.array([se[sc]for sc in scenes])
        mat={}
        for a in arms:
            rows=[r for r in segment if r['arm']==a]
            out=[np.array([[r[k]for k in MEAS]for r in rows if r['scene']==sc])for sc in scenes]
            mat[a]=np.array([avg(x)for x in out])
            base=dict(model=m,arm=a,part=part)
            for sc,x,vals in zip(scenes,out,mat[a]):
                per.append(dict(**base,scene=sc,fold=se[sc],n=len(x),**dict(zip(MEAS,vals))))
            for group in ('macro','episode',*SEEDS):
                sel=np.ones(len(scenes),bool)if isinstance(group,str)else order==group
                x=mat[a][sel]
                if group=='episode':x=np.concatenate(out)
                macro.append(dict(**base,group=group,n=len(x),**dict(zip(MEAS,avg(x)))))
        rng=np.random.default_rng(231)
        w=rng.multinomial(len(scenes),[1/len(scenes)]*len(scenes),size=5000)
        for b in ['base','shuffled','count','joint_base','unfiltered','separate','permuted']:
            for a in arms:
                if a==b:continue
                v=mat[a]-mat[b]
                result=avg(v)
                ci=np.quantile(avg(v,w),[.025,.975],axis=0)
                for i,k in enumerate(MEAS):
                    pair.append(dict(model=m,arm=a,part=part,ref=b,metric=k,n=int(np.isfinite(v[:,i]).sum()),
                        mean=result[i],lo=ci[0,i],hi=ci[1,i]))
        if part=='full':
            for row in macro:
                if row['group']=='macro':print(row['arm'],*(round(row[k],4) for k in (*BASE,'any_acc','any_both','any_margin')))
    dumpcsv(DST/f'fits_summary_{m}.csv',macro)
    dumpcsv(DST/f'fits_scenes_{m}.csv',per)
    dumpcsv(DST/f'fits_contrasts_{m}.csv',pair)
    print('complete',m,len(data),len(macro))
if __name__=='__main__':report(sys.argv[1])
