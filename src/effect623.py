"""Within-prompt contrasts and controls for language, retrieval, exposure and syntactic constraints."""
import sqlite3,sys,os,collections,itertools
import contrast610 as past
import ground622 as sim
from ground622 import cross,ROOT,Path,sha,hx,load,put,lib,data,mix,lang
from contrast610 import np,trend,write
OUT=ROOT/'results/program/623'
BASE=('valid','joint','routine','item','place','inputs','outputs','copy','copy_wrong')
NATIVE=('win','at15','steps','invalid','missed','falsewin')
def originals(a,lines,keys):
    rows,used,stamp=past.read(a.m,a.clean,'0',a.decoder,'parse')
    r=past.LOGS[a.decoder]/a.m/a.clean/'0'
    ref=load(r/'checked.json')
    tag='ask599'if a.decoder=='open'else 'syntax605'
    d=ROOT/'runs'/('_'.join([tag,a.m,a.clean,'0',ref['job']]))
    z=load(d/'sealed.json')
    assert ref['seal']==sha(d/'sealed.json') and z['out']==sha(d/'outputs.json')
    original=load(d/'outputs.json')
    details=[]
    for v,own in [('D','HH'),('T','TT')]:
        for mem,n in [('00','0'),(own,'3')]:
            prev=original[v+'6_'+n]
            current=lines[v+mem]
            assert all(prev[k]['digest']==current[k]['digest']for k in keys)
            details.append(dict(reader=v,memory=mem,inputs=len(keys),changed=sum(used[v+n][k]['text']!=current[k]['text']for k in keys)))
    return details,stamp
def sets(a,mode):
    if mode=='native':
        (lines,goals,lookup,jobs,routes),paths,proof=sim.checked(a)
    else:
        assert mode=='parse'
        (lines,goals,lookup,jobs,routes),sig=sim.tests(a);proof=hx(sig)
        paths=None
    keys=list(goals)
    messages,digest,ranks,table=cross.queries(a)
    original,stamp=originals(a,lines,keys)
    assert digest==load(cross.dest(a)/'checked.json')['keys']
    bank=lib.verified()
    _,desc=lib.audit.enrolled()
    rooms=[desc[k]['room']for k in keys]
    fields=BASE+(NATIVE if paths else ())
    rows=[];arr={};scores=[]
    for v,mem in itertools.product(cross.READERS,cross.LEVELS):
        tag=v+mem
        items=[]
        for k in keys:
            code=routes[tag][k]
            x=lines[tag][k];case,form=jobs[code]
            assert k==case and form==lib.decode(x['text'],bank)
            y=tuple(lib.label(form))if form else (None,None,None)
            c,o,p=(int(u==q)for u,q in zip(y,lib.audit.triple(desc[k])))
            examples=[table[mem[1]][b]for b in ranks[mem[0]][k]]if mem!='00'else []
            copy=int(form is not None and lib.emit(form)in [s['call']for s in examples])
            joint=c*o*p
            row=dict(tag=tag,case=k,room=desc[k]['room'],task=lib.audit.triple(desc[k])[0],
                     valid=int(bool(form)),joint=joint,routine=c,item=o,place=p,inputs=x['inputs'],outputs=x['outputs'],
                     copy=copy,copy_wrong=copy*(1-joint))
            if paths:
                out=paths[code];w=out['win'];n=out['steps']
                assert out['case']==k and out['first']==goals[k]['reset']
                row.update(win=w,at15=w*int(n<=15),steps=n,invalid=out['invalid'],missed=joint*(1-w),falsewin=w*(1-joint))
            rows.append(row)
            items.append([row[f]for f in fields])
        arr[tag]=np.asarray(items)
        assert arr[tag].shape==(120,len(fields))
        scores.append(dict(arm=tag,n=len(keys),**dict(zip(fields,map(int,arr[tag].sum(0))))))
    return keys,rooms,fields,arr,dict(cases=rows,summary=scores,alignment=original),dict(raw=proof,prior=stamp)
def contrasts(arr):
    def gain(v,m):return arr[v+m]-arr[v+'00']
    for v in cross.READERS:
        for mem in cross.LEVELS[1:]:
            yield v+'_'+mem,gain(v,mem)
        for pair in ('HH-TH','HT-TT','HH-HT','TT-TH','HH-RH','TT-RT'):
            a,b=pair.split('-');yield v+'_'+pair,arr[v+a]-arr[v+b]
    for mem in cross.LEVELS:
        for a,b in ('DT','XY','XD','YT'):
            yield a+'-'+b+'_'+mem,arr[a+mem]-arr[b+mem]
        if mem!='00':
            for a,b in ('DT','XY','XD','YT'):
                yield 'interaction_'+a+b+'_'+mem,gain(a,mem)-gain(b,mem)
            yield 'exposure_'+mem,gain('X',mem)-gain('Y',mem)-gain('D',mem)+gain('T',mem)
    yield 'own_before',gain('D','HH')-gain('T','TT')
    yield 'own_after',gain('X','HH')-gain('Y','TT')
def run(mode,*args):
    a=cross.config(*args)
    keys,rooms,fields,arr,results,inputs=sets(a,mode)
    weights,omit=trend.plan(rooms,past.score.SALT)
    effects=[]
    for contrast,delta in contrasts(arr):
        avg=delta.mean(0);low,high=np.quantile(weights@delta,[.025,.975],axis=0)
        leave=omit@delta
        for i,k in enumerate(fields):
            effects.append(dict(contrast=contrast,metric=k,estimate=avg[i],lo=low[i],hi=high[i],
                minimum=leave[:,i].min(),maximum=leave[:,i].max(),up=int((delta[:,i]>0).sum()),down=int((delta[:,i]<0).sum())))
    assert len({e['contrast']for e in effects})*len(fields)==len(effects)
    results['effects']=effects
    dest=OUT/a.m/a.clean/a.mixed/a.decoder/mode;dest.mkdir(exist_ok=False,parents=True)
    files={k:write(dest/(k+'.csv'),v)for k,v in results.items()}
    print('verified',put(dest/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],args=vars(a),mode=mode,files=files,
         code={p.name:sha(p)for p in map(Path,[__file__,past.__file__,sim.__file__,cross.__file__,trend.__file__])},
         inputs=inputs,keys=hx(keys),rooms=len(set(rooms)),K=trend.K)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
