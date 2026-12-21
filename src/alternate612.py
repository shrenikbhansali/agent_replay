"""Exhaustively test alternate licensed calls on authored acquisition histories."""
import sqlite3,sys,time,os,collections,itertools
import execute602 as check
from execute602 import ROOT,Path,sha,put,hx,load,lib,data,lang
OUT=ROOT/'results/program/612'
DOC=ROOT/'notes/612_pre.md'
def pins():
    return dict(source=data.pins(),plan=sha(DOC),script=sha(Path(__file__)),replay=sha(Path(check.__file__)),bank=sha(data.LOCK))
def cases(index):
    assert index in ('0','1')
    bank,history=data.verified()
    stages=data.training(history,'olmo1','D')[1:]
    training=sum(stages,[])
    assert len(training)==563
    ids={hx(k):k for k in lang.src.frame.requests('home','I')}
    order=sorted(training,key=lambda q:hx([10612,q['key']]))[int(index)::2]
    assert all(t['key']in ids for t in order)
    tasks=[];goals={};references={}
    for t in order:
        key=t['key'];k=ids[key];p=lib.decode(t['call'],bank)
        assert p and lib.emit(p)==t['call']and k not in goals
        goals[k]=t['q'];references[key]=p['code']
        for code in sorted(bank):
            msg=lib.emit(dict(p,code=code));form=lib.decode(msg,bank)
            assert form and form['code']==code and form['obj']==p['obj']and form['place']==p['place']
            tasks.append((k,form))
    assert len(tasks)==len(goals)*6
    return tasks,goals,references
def run(index,*prior):
    tic=time.monotonic();sig=pins()
    job=os.environ['SLURM_JOB_ID'];origin=prior[0]if prior else job
    tasks,goals,ref=cases(index)
    folder=OUT/index/origin
    token=hx([tasks,goals,ref])
    if not prior:
        actual=[]
        with data.wording.native(goals)as workers:
            env=lang.Session('home',workers,goals)
            locator=lib.Locator('hand',[])
            for lo,part in lang.core.slices(tasks,'home'):
                keys,forms=zip(*part);init=env.start(keys)
                paths=lib.execute(env,keys,init,forms,locator);env.finish()
                for k,q,r in zip(keys,forms,paths):
                    assert hx(k)==r['case']
                    actual.append(dict(**r,code=q['code'],demo=ref[r['case']]))
                if lo%96==0 or len(actual)==len(tasks):
                    print('played',len(actual),len(tasks),round(time.monotonic()-tic,2),flush=True)
        assert len(actual)==len(tasks)and sig==pins()
        print('sealed',put(folder/'seal.json',dict(source=token,job=job,index=index,pins=sig,
              file=put(folder/'calls.json',actual),seconds=time.monotonic()-tic)),flush=True)
    lock=load(folder/'seal.json');actual=load(folder/'calls.json')
    assert lock['file']==sha(folder/'calls.json')and lock['source']==token and lock['job']==origin
    assert lock['pins']==sig and lock['index']==index and len(actual)==len(tasks)
    with data.wording.native(goals)as workers:
        env=lang.Session('home',workers,goals)
        for lo,part in lang.core.slices(tasks,'home'):
            keys,forms=zip(*part);init=env.start(keys);rows=actual[lo:lo+len(keys)]
            assert all(x['code']==f['code']and x['demo']==ref[hx(k)]for x,f,k in zip(rows,forms,keys))
            check.verify(env,keys,init,forms,None,rows);env.finish()
            if lo%96==0 or lo+len(rows)==len(tasks):
                print('verify',lo+len(rows),len(tasks),round(time.monotonic()-tic,2),flush=True)
    assert sig==pins()
    print('verified',put(OUT/index/'verified.json',dict(job=job,origin=origin,seal=sha(folder/'seal.json'),
          total=len(tasks),actions=sum(x['steps']for x in actual),seconds=time.monotonic()-tic)))
def approved(index):
    f=OUT/index/'verified.json';sig=load(f)
    path=f.parent/sig['origin'];seal=load(path/'seal.json')
    assert sig['seal']==sha(path/'seal.json')and seal['file']==sha(path/'calls.json')and seal['pins']==pins()
    assert seal['source']==hx(list(cases(index)))and seal['index']==index
    return load(path/'calls.json'),sha(f)
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
