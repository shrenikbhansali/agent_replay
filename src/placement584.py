"""Hold target missions fixed while assigning the source of weights, executable rules and memory."""
import sqlite3,os,sys,time,collections
import practice583 as practice
from practice583 import ROOT,Path,sha,hx,put,load,board,frame,grid,core,deploy,panel,t,json,interface,BUNDLES,data,NS
OUT=ROOT/'results/program/584'
def config(m,train,w,h,group):
    assert train.isdecimal() and len(w)==1 and len(h)==1 and 1<=len(set(group))==len(group)<=3
    assert set(w+h+group)<=set(data.STATES)
    a=practice.options(m)
    return NS(m=m,train=train,w=w,h=h,group=group,seed=a.seed)
def folder(a,job):
    return ROOT/'runs'/('_'.join(['placement584',a.m,a.train,a.w+a.h+a.group,job]))
def destination(a):return OUT/a.m/a.train/(a.w+a.h+a.group)
def pins(m):
    x=interface.pins(m)
    x['files'].update(practice.pins(m)['files'])
    x['files'][str(Path(__file__).resolve().relative_to(ROOT))]=sha(Path(__file__))
    return x
def router(obj,h,m,verify):
    memory,program=obj[m][0],obj[h][1]
    r=deploy.Route('grid',dict(H=program),memory,'H'if m=='0'else'S',verify)
    assert r.rules[:len(program)]==program and len(r.rules)==len(program)+int(m!='0')
    assert (r.query is None)==(m=='0')
    return r
def ref(a,job):
    path=folder(a,job)
    stamp=load(path/'complete.json')
    assert stamp['job']==job and vars(a)==load(path/'args.json')and stamp['pins']==pins(a.m)
    assert stamp['source']==sha(path/'source.tar.gz') and stamp['env']==sha(path/'environment.json')
    assert stamp['rollouts']==sha(path/'rollouts.jsonl')
    env=load(path/'environment.json')
    assert env['seed']==a.seed and env['rank']==8 and env['target']=='full'and env['model']==load(ROOT/'env'/(a.m+'.json'))
    return stamp
def state(doc,pack,source,files,u,w):
    prepared={v:data.released(doc,pack,u,v)for v in data.STATES}
    fp=None
    if w!='0':
        tag=str(u)+w
        fp=practice.adapter(source,tag)
        assert sha(fp)==files[tag]
    return prepared,fp
def annotate(k,r,q,u):
    x=interface.stats(k,r,q,u)
    path=r['path']
    assert x['steps']==x['calls']+x['automated']
    x.update(transcript=hx([z['cmd']for z in path]),first_cmd=hx(path[0]['cmd']),
        legal=sum(z['legal']for z in path),model_legal=sum(z['legal']for z in path if z['reader']is not None))
    assert x['legal']+x['invalid']==x['queries']==x['actions']//2
    assert 0<=x['case_actions']<=x['automated']
    return x
def line(f,tag):
    cell,u,r=json.loads(next(f))
    assert [cell,u]==tag
    return r
def run(command,*args):
    start=time.monotonic();assert command in ('play','grade')
    verify=command=='grade'
    if verify:job,*args=args
    else:job=os.environ['SLURM_JOB_ID']
    a=config(*args);path=folder(a,job);out=destination(a)
    with interface.session():
        doc,pack=data.access();sig=pins(a.m)
        source,files,proof=practice.checked(practice.options(a.m),a.train)
        stats={v:[]for v in a.group};meters=[];timing=[]
        if verify:
            stamp=ref(a,job)
            assert stamp['training']==proof
            tr=panel.FixedSize(t.tokenizer(a.m))
        else:
            import torch
            from schoollm import loadweights
            torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
            path.mkdir(parents=True,exist_ok=False)
            archive=panel.snapshot(path,sig);put(path/'args.json',vars(a))
            actor=t.actor(a.m,path,a.seed,.0001);tr=actor.tok;call=core.modelcall(actor)
        with (path/'rollouts.jsonl').open('r'if verify else'x')as f,grid.world()as (guard,cls):
            for u in BUNDLES:
                keys=data.keys(doc,u)['test']
                obj,wp=state(doc,pack,source,files,u,a.w)
                if not verify:
                    actor.reset()
                    if wp is not None:loadweights(actor,wp)
                    else:assert all(torch.equal(p,v)for p,v in zip(actor.params,actor.initial))
                    actor.net.eval()
                for v in a.group:
                    tag=a.w+a.h+v
                    tic=time.monotonic()
                    route=router(obj,a.h,v,verify)
                    if verify:
                        old=[line(f,[tag,u])for k in keys]
                        call=panel.validation.recorded(tr,old)
                    env=interface.Session(guard,cls,doc,verify)
                    played=interface.execute(env,keys,route,tr,call)
                    if verify:
                        assert hx(played)==hx(old)
                        stats[v].extend(annotate(k,r,route,u)for k,r in zip(keys,played))
                    else:
                        for r in played:print(json.dumps([tag,u,r],ensure_ascii=False,allow_nan=False,separators=(',',':')),file=f)
                        f.flush()
                        timing.append(dict(bundle=u,cell=tag,elapsed=time.monotonic()-tic))
                    meters.append(dict(bundle=u,cell=tag,weight=sha(wp)if wp else None,program=hx(route.rules),
                        memory=route.history,**panel.charge(played)))
                    print('verified'if verify else'played',u,tag,len(played),round(time.monotonic()-tic,2),
                        round(time.monotonic()-start,1),flush=True)
            if verify:assert not f.read().strip()
        assert sig==pins(a.m) and all(v['n']==64 for v in meters)
        if verify:
            tr.check()
            assert meters==stamp['meters'] and all(len(z)==512 for z in stats.values())
            out.mkdir(parents=True,exist_ok=False)
            payload={a.w+a.h+v:put(out/(a.w+a.h+v+'.json'),z)for v,z in stats.items()}
            print('locked',put(out/'graded.json',dict(job=job,check=os.environ['SLURM_JOB_ID'],args=vars(a),
                  receipt=sha(path/'complete.json'),files=payload,elapsed=time.monotonic()-start)))
        else:
            print('sealed',put(path/'complete.json',dict(job=job,pins=sig,source=archive,training=proof,env=sha(path/'environment.json'),
                  rollouts=sha(path/'rollouts.jsonl'),meters=meters,timing=timing,elapsed=time.monotonic()-start)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
