"""Aggregate translation and verified episode outcomes, conditional on new family order."""
import sqlite3,os,sys,collections,itertools,math
import roll651 as sim
import score630 as course
from score630 import ROOT,Path,hx,sha,put,load,write,trend,np,lib,data
from roll651 import apply
OUT=ROOT/'results/program/652'
def origin(a,mode):
    if mode=='fixed':
        obj,paths,prior=sim.checked(a)
        refs=dict(play=prior)
    else:obj,refs=sim.decisions(a);paths={}
    file=apply.cur.OUT/'cohorts.json';pub=load(file)
    refs['score']=sha(file)
    assert refs['score']==load(apply.cur.LOCK)['proof']
    _,meta=lib.audit.enrolled()
    rows=[]
    for name,lines in obj['msgs'].items():
        for tag,choices in obj['routes'].items():
            bank=apply.history(0 if tag=='old'else 8)[0]
            k={'before':0,'eight':8,'later':32}.get(tag)
            samples={z['key']:z for z in apply.history(k)[1]}if k!=None else {}
            for i,u in choices.items():
                txt=lines[u];p=lib.decode(txt['text'],bank)
                assert p and lib.emit(p)==txt['text']
                r=meta[i];q=data.lessons.human(r)
                correct=lib.audit.triple(r);pred=lib.label(p)
                f,s,t=map(int,[q==w for q,w in zip(correct,pred)])
                demo=[samples[j]for j in obj['examples'][tag][i]]
                line=dict(case=i,role=pub['roles'][i],room=r['room'],update=name,tag=tag,reference=correct[0],
                   call=txt['text'],routine=f,item=s,place=t,joint=f*s*t,inputs=txt['inputs'],outputs=txt['outputs'],
                   matched=int(any(z['call'].split(' | ')[0]==p['code']for z in demo)),
                   exact=int(any(data.lessons.norm(q)==data.lessons.norm(z['q'])for z in demo)))
                if paths:
                    arm=obj['trials'][name][tag][i]
                    out=paths[arm]
                    assert out['case']==i and out['mission']==hx(q) and obj['calls'][arm]['form']==p
                    win=out['win'];n=out['steps']
                    line.update(win=win,at15=int(win and n<=15),steps=n,invalid=out['invalid'],
                           calls=1,missed=line['joint']*(1-win),falsewin=win*(1-line['joint']))
                rows.append(line)
    return rows,refs
def contrasts(a,tab):
    active='eight'if a.k==8 else 'later'
    for n in apply.fit.STEPS:
        for v in apply.fit.CHOICES:
            u=v+str(n)
            for c in ['old','plain','before','eight','later']:
                yield u+'-N@'+c,tab[u,c]-tab['N',c]
            yield u+'@later-eight',tab[u,'later']-tab[u,'eight']
            yield u+'@latest-plain',tab[u,active]-tab[u,'plain']
        for v,w in ('LM','LT','LF','TF','XM','XL','XV','VL'):
            u=v+str(n);z=w+str(n)
            label=u+'-'+z
            for mode in ['plain','before','eight','later']:
                yield label+'@'+mode,tab[u,mode]-tab[z,mode]
            yield label+'@latest-plain',(tab[u,active]-tab[z,active])-(tab[u,'plain']-tab[z,'plain'])
            yield label+'@matched',tab[u,active]-tab[z,'plain']
def summarize(a,rows,mode):
    fields=['routine','joint','item','place','inputs','outputs','matched','exact']
    if mode=='fixed':fields.extend(['win','at15','steps','calls','invalid','missed','falsewin'])
    table={(r['update'],r['tag'],r['case']):r for r in rows}
    cells=sorted({(u,t)for u,t,i in table})
    order=[r['key']for r in apply.public()]
    assert len(table)==len(rows)==len(cells)*120
    assert len(cells)==5*(1+len(apply.fit.CHOICES)*len(apply.fit.STEPS))
    summary=[];effects=[]
    for name,parts in [('all','ECHR'),('early','E'),('later','CHR'),('C','C'),('H','H'),('R','R')]:
        keys=[q for q in order if table['N','old',q]['role']in parts]
        clusters=[table['N','old',q]['room']for q in keys]
        assert len(keys)=={'all':120,'early':60,'later':60}.get(name,20)
        weights,omit=trend.plan(clusters,course.SEED)
        base=dict(group=name,n=len(keys),rooms=len(set(clusters)))
        grid={}
        for u,t in cells:
            values=np.array([[table[u,t,k][m]for m in fields]for k in keys])
            summary.append(dict(**base,update=u,tag=t,**dict(zip(fields,map(int,values.sum(0))))))
            grid[u,t]=values[:,fields.index('win'if mode=='fixed'else'joint')]
        pairs=list(contrasts(a,grid))
        assert len(pairs)==len(dict(pairs))
        mat=np.array([z for k,z in pairs]).T
        lo,hi=np.quantile(weights@mat,[.025,.975],axis=0);drop=omit@mat
        for i,(k,v)in enumerate(pairs):
            effects.append(dict(**base,contrast=k,estimate=v.mean(),lo=lo[i],hi=hi[i],minimum=drop[:,i].min(),maximum=drop[:,i].max(),
                         up=int((v>0).sum()),down=int((v<0).sum())))
    return dict(summary=summary,effects=effects,cases=rows)
def run(mode,*args):
    assert mode in ('fixed','parse')
    a=apply.conf(*args)
    rows,refs=origin(a,mode)
    book=summarize(a,rows,mode);loc=OUT/a.m/a.fitted/mode
    loc.mkdir(parents=True,exist_ok=False)
    fields={k:write(loc/(k+'.csv'),v)for k,v in book.items()}
    field='win'if mode=='fixed'else'joint'
    for g in ('all','later'):
        for tag in ('plain','eight','later'):
            print(g,tag,{z['update']:z[field]for z in book['summary']if z['group']==g and z['tag']==tag})
        print(g,'switch',*[round(v,4)for z in book['effects']if z['group']==g and z['contrast']=='L96-M96@latest-plain'
               for v in (z['estimate'],z['lo'],z['hi'])])
    print('verified',put(loc/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],files=fields,args=vars(a),refs=refs,
          code={p.name:sha(p)for p in map(Path,[__file__,sim.__file__,apply.__file__,course.__file__,trend.__file__])},resamples=trend.K)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
