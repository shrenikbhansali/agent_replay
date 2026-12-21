"""Matched game stream, two representations of action and matched/increased primitive supervision."""
import sqlite3,sys,os,itertools,collections
import direct609 as direct
import contrast610 as joint
from contrast610 import ROOT,Path,sha,hx,put,load,trend,lib,ask,np,write
OUT=ROOT/'results/program/615'
MEASURES=('win','at15','steps','invalid','inputs','outputs','calls')
PLAN=ROOT/'notes/607_pre.md'
def cost(rows,f):
    return dict(**{'train_'+k:sum(r['budget'][k]for r in rows)for k in ('steps','inputs','outputs','slots')},
                train_seconds=sum(r[f]for r in rows))
def arms(m,sources,fit,mode):
    assert mode in ('early','open','both')
    _,meta,fitstamp=ask.fits.access(m,fit)
    groups,desc=lib.audit.enrolled()
    keys=list(map(hx,groups['probe']));assert len(keys)==120
    rooms=[desc[k]['room']for k in keys]
    task=[lib.audit.triple(desc[k])[0]for k in keys]
    assert set(collections.Counter(task).values())=={20}
    X={};stats=[];evidence={}
    def record(tag,rows,charge):
        assert [x['case']for x in rows]==keys
        y=np.asarray([[int(x[f])for f in MEASURES]for x in rows])
        assert y.shape==(120,len(MEASURES)) and (y>=0).all()and (y[:,0]>=y[:,1]).all()
        stats.append(dict(tag=tag,n=len(rows),**charge,**dict(zip(MEASURES,map(int,y.sum(0))))))
        X[tag]=y
    # Check the original call snapshots before enrolled installs the primitive parser.
    evidence['fit']=fitstamp
    languages=('0',)if mode=='early'else ('0','T')
    cache={l:ask.requests(ask.config(m,fit,l))for l in languages}
    prices={};ref={}
    for v,j in sources.items():
        _,steps,evidence['fit'+v]=direct.train.approved(direct.train.config(m,v),j)
        ref[v]=steps
        prices[v]=cost(steps,'seconds')
    prices['W']=cost(ref['D'][:1],'seconds')
    calls={v:cost([meta[ask.fits.name(v,i)]for i in range(1 if v=='W'else 7)],'time')for v in 'WDT'}
    for v in 'WDT':
        for k in ('train_steps','train_slots'):
            assert calls[v][k]==prices[v][k]
    assert prices['R']['train_steps']==4*prices['D']['train_steps']
    for l in languages:
        qs,evidence['description'+l]=cache[l]
        assert [x['key']for x in qs]==keys
        types='DT'if l=='T'else ('DTR'if mode=='early'else 'WDTR')
        for c in 'om'if mode=='both'else 'o':
            for v in types:
                p='D'if v=='W'else v
                a=direct.options(m,p,sources[p],'0'if v=='W'else '6',l,'open'if c=='o'else 'menu')
                tag='p'+c+l+v
                rows,evidence[tag]=direct.certified(a)
                assert all(x['first']==y['reset']and x['mission']==hx(y['q'])for x,y in zip(rows,qs))
                if c=='m':assert not any(x['invalid']for x in rows)
                record(tag,[dict(x,calls=x['steps'])for x in rows],prices[v])
            decoder='open'if c=='o'else 'syntax'
            scored,_,evidence['calls'+c+l]=joint.read(m,fit,l,decoder,'native')
            for v in types.replace('R',''):
                w=[dict(x,calls=1)for x in scored if x['locator']=='hand'and x['arm']==v+'0']
                record('c'+c+l+v,w,calls[v])
    return keys,rooms,task,X,stats,evidence
def pairs(X):
    for a,b in itertools.combinations(X,2):
        if a[2]!=b[2]:continue
        if a[0]!=b[0] and (a[1]!=b[1]or (a[3]!=b[3]and a[3]+b[3]!='RD')):continue
        if a[0]==b[0]and a[1]!=b[1]and a[3]!=b[3]:continue
        direction=lambda k:(int(k[0]=='c'),int(k[1]=='m'),'WTRD'.index(k[3]))
        y,x=sorted((a,b),key=direction)
        yield x+'-'+y,X[x]-X[y]
    if 'poTD'in X:
        for s in ('o','m'):
            if 'p'+s+'TD'not in X:continue
            for p in 'pc':
                u,v=p+s+'0',p+s+'T'
                yield p+s+'-language-gap',(X[u+'D']-X[u+'T'])-(X[v+'D']-X[v+'T'])
            u,v='c'+s+'0','p'+s+'0'
            yield s+'-DT-interaction',(X[u+'D']-X[u+'T'])-(X[v+'D']-X[v+'T'])
def main(m,fit,mode,*jobs):
    assert len(jobs)==3 and len(set(jobs))==3
    keys,rooms,task,X,stats,refs=arms(m,dict(zip('DTR',jobs)),fit,mode)
    weights,omit=trend.plan(rooms,joint.score.SALT)
    eff=[]
    for pair,y in pairs(X):
        avg=y.mean(0);lo,hi=np.quantile(weights@y,[.025,.975],axis=0);drop=omit@y
        for i,k in enumerate(MEASURES):
            eff.append(dict(contrast=pair,metric=k,estimate=avg[i],lo=lo[i],hi=hi[i],minimum=drop[:,i].min(),
                            maximum=drop[:,i].max(),better=int((y[:,i]>0).sum()),worse=int((y[:,i]<0).sum())))
    breakdown=[]
    for fam in sorted(set(task)):
        for tag,Y in X.items():
            y=Y[np.array(task)==fam]
            breakdown.append(dict(task=fam,arm=tag,n=len(y),**dict(zip(MEASURES,map(int,y.sum(0))))))
    p=OUT/m/mode;p.mkdir(parents=True,exist_ok=False)
    files={k:write(p/(k+'.csv'),v)for k,v in [('summary',stats),('families',breakdown),('effects',eff)]}
    print('verified',put(p/'checked.json',dict(files=files,inputs=refs,m=m,mode=mode,jobs=list(jobs),fit=fit,
         code={t.name:sha(t)for t in (Path(__file__),Path(joint.__file__),PLAN,Path(trend.__file__))},
         job=os.environ['SLURM_JOB_ID'],rooms=len(set(rooms)),tasks=hx(task),keys=hx(keys),K=trend.K)))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
