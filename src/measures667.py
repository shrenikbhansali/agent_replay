"""Blind-log readouts on instruction repeats, new trials and the final common panel."""
import sqlite3,os,sys,time,collections,itertools
import behave666 as run
import score630 as score
from score630 import ROOT,Path,hx,sha,put,load,write,trend,np,lib,data
from behave666 import apply
OUT=ROOT/'results/program/667'
def fetch(a,mode):
    refs={}
    if mode=='parse':obj,refs=run.decisions(a);paths={}
    else:
        obj,paths,refs['game']=run.checked(a)
    _,desc=lib.audit.enrolled()
    norm=data.lessons.norm
    rows=[]
    for v,parsed in obj['msgs'].items():
        i=int(v[-1]);variant=v[:-1];idx=str(i)
        bank,archive,_=apply.fit.state(a.order,i)
        arr={z['key']:z for z in archive}
        tests=apply.cohort(a.order,i)
        used={x['case']:x for t in range(i+1)for x in apply.fit.released(a.order,t)if lib.bind(x,bank)}
        valid={tuple(lib.label(lib.bind(x,bank)))for x in used.values()}
        strings={norm(x[f])for x in used.values()for f in (('q','second')if variant[0]=='V'else ('q',))}
        for tag,mapping in obj['routes'][idx].items():
            assert tag in ('plain','live')
            for j,x in enumerate(tests):
                k=x['case'];msg=parsed[mapping[k]]
                form=lib.decode(msg['text'],bank)
                correct=lib.audit.triple(desc[k]);pred=lib.label(form)
                yes=[int(z==w)for z,w in zip(correct,pred,strict=True)]
                f,s,t=yes
                examples=[arr[k2]for k2 in obj['examples'][idx][tag][k]]
                assert len(examples)==3*(tag=='live')
                status='repeat'if j<32 else 'new'if j<116 else 'past'
                row=dict(case=k,order=a.order,stage=i+1,status=status,variant=variant,tag=tag,goal=hx(correct),
                    room=desc[k]['room'],role=correct[0],family=desc[k]['family'],call=msg['text'],joint=f*s*t,routine=f,item=s,place=t,
                    eligible=int(k in used),composition=int(correct in valid),verbatim=int(norm(x['q']) in strings),
                    selfread=int(k in [r['key']for r in examples]),
                    selfavailable=int(k in arr),copy=int(any(y['call']==msg['text']for y in examples)),
                    inputs=msg['inputs'],outputs=msg['outputs'])
                if status!='repeat':assert k not in used and k not in arr
                if paths:
                    key=obj['trials'][v][tag][k]
                    rec=paths[key]
                    assert rec['case']==k and rec['mission']==hx(x['q'])and obj['calls'][key]['form']==form
                    win=rec['win'];n=rec['steps']
                    row.update(win=win,at15=int(win and n<=15),steps=n,invalid=rec['invalid'],calls=1,
                          missed=row['joint']*(1-win),falsewin=win*(1-row['joint']))
                rows.append(row)
    assert len(rows)==len(a.fits)*2*(6*116+5*84)
    return rows,refs
def partition(rows):
    out=collections.defaultdict(list)
    for r in rows:
        if r['status']!='past':out[r['status']].append(r)
        if r['stage']==6 and r['status']!='repeat':out['end'].append(r)
    return out
def summarize(a,rows,mode):
    measures=['joint','routine','item','place','inputs','outputs','eligible','verbatim','composition','selfavailable','selfread','copy']
    if mode=='fixed':measures+=['win','at15','steps','invalid','calls','missed','falsewin']
    summary=[];effects=[];stage=[]
    for subset,group in partition(rows).items():
        cells=collections.defaultdict(dict)
        for r in group:
            same=cells[r['variant'],r['tag']]
            assert r['case']not in same
            same[r['case']]=r
        keys=sorted(next(iter(cells.values())))
        assert len(keys)==(192 if subset=='repeat'else 504)
        assert all(sorted(x)==keys for x in cells.values())
        rooms=[next(iter(cells.values()))[k]['room']for k in keys]
        weights,_=trend.plan(rooms,10667)
        base=dict(group=subset,n=len(keys),rooms=len(set(rooms)),order=a.order)
        answers={};diff={}
        for label,tab in cells.items():
            vals=np.asarray([[tab[k][f]for f in measures]for k in keys])
            v,t=label
            summary.append(dict(**base,variant=v,tag=t,**dict(zip(measures,map(int,vals.sum(0))))))
            answers[label]=vals[:,measures.index('joint'if mode=='parse'else 'win')]
            for s in sorted({r['stage']for r in tab.values()}):
                sub=vals[[tab[k]['stage']==s for k in keys]]
                stage.append(dict(group=subset,order=a.order,stage=s,n=len(sub),variant=v,tag=t,**dict(zip(measures,map(int,sub.sum(0))))))
        for v in a.fits:diff[v+'@live-plain']=answers[v,'live']-answers[v,'plain']
        for x,y in itertools.combinations(a.fits,2):
            for t in ('plain','live'):diff[y+'-'+x+'@'+t]=answers[y,t]-answers[x,t]
            diff[y+'-'+x+'@live-plain']=diff[y+'@live-plain']-diff[x+'@live-plain']
        mat=np.stack(list(diff.values()),axis=1)
        lo,hi=np.quantile(weights@mat,[.025,.975],axis=0)
        for j,(label,v)in enumerate(diff.items()):
            effects.append(dict(**base,contrast=label,estimate=v.mean(),lo=lo[j],hi=hi[j],up=int((v>0).sum()),down=int((v<0).sum())))
    assert len(summary)==6*len(a.fits)
    return dict(summary=summary,effects=effects,stage=stage,cases=rows)
def main(mode,*args):
    assert mode in ('parse','fixed')
    a=apply.conf(*args);rows,refs=fetch(a,mode)
    docs=summarize(a,rows,mode);loc=OUT/a.m/a.order/a.label/mode
    loc.mkdir(exist_ok=False,parents=True)
    files={k:write(loc/(k+'.csv'),v)for k,v in docs.items()}
    field='win'if mode=='fixed'else'joint'
    for label in ('repeat','new','end'):
        for tag in ('plain','live'):
            print(label,tag,{r['variant']:r[field]for r in docs['summary']if r['group']==label and r['tag']==tag},flush=True)
    print('verified',put(loc/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],files=files,args=vars(a),refs=refs,
          code={p.name:sha(p)for p in map(Path,[__file__,run.__file__,apply.__file__,score.__file__,trend.__file__])},resamples=trend.K)))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
