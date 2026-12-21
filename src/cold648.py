"""Cold start on three easy task types. The learner reads only the released prefix."""
import sqlite3,sys,os,collections,time,itertools,math
import split647 as cur
import full616 as full
from full616 import ROOT,Path,hx,sha,put,load,data,panel,t,lib,NS,demo,lang
from schoollm import tokenize
OUT=ROOT/'results/program/648'
def config(m,v):
    assert v in ('D','C')
    a=demo.options(m);a.v=v
    return a
def pins(a):
    files=[Path(__file__),Path(cur.__file__),Path(full.__file__),Path(data.__file__),Path(demo.__file__),
      Path(lib.__file__),Path(t.__file__),Path(panel.__file__),Path(lib.policy.__file__),lib.policy.PUBLIC,cur.DOC,cur.LOCK,
      ROOT/'env'/(a.m+'.json')]+[ROOT/'src'/(k+'.py') for k in ('trace499','lmcore','schoollm','train500','generate526','seal511')]
    return dict(files={str(k.resolve().relative_to(ROOT)):sha(k) for k in files})
def release(name):
    manifest=load(cur.LOCK)
    assert name in manifest['files']
    path=cur.OUT/(name+'.json')
    item=load(path)
    assert hx(item)==sha(path)==manifest['files'][name]
    return item
def prefix():
    early=release('early')
    assert list(map(len,early))==[60]+[48]*6
    assert all(set(g)=={'case','q','approved','steps'} for b in early for g in b)
    assert len(set(g['case']for b in early for g in b))==348
    return early
def direct(q,obs,menu,past):
    states=[z['obs']for z in past]+[obs]
    intro,mark,goal=states[0].partition(data.lessons.PREFIX)
    assert mark and goal.strip()==q.strip()and menu and all(menu)
    text=('You operate a robot in a text game. Finish the task using as few actions as possible. '
          'Use only object and location names with their numbers. Go to likely places, open closed containers, '
          'locate the desired item and take it before using, treating or delivering it. '
          'Go to the relevant place before an action there. Do not repeat ineffective actions.\n\n'
          'Starting observation:\n'+intro.strip()[-1800:]+'\nGoal: '+q)
    if len(past)>7:text+='\nPrevious commands: '+' | '.join(m['cmd']for m in past[:-7])[-900:]
    if past:text+='\nRecent interaction:\n'+'\n'.join('> '+m['cmd']+'\n'+o.strip()[-420:]for m,o in list(zip(past,states[1:]))[-7:])[-2360:]
    return text+'\nGoal: '+q+'\nAvailable commands: '+' | '.join(menu)+'\nGive only the single next game command on one line, without explanation.'
def message(x,bank,near=()):
    intro=('You control a robot in a household game. Translate the request to one available routine, the object '
           'it acts on and the destination. Use the game names, even if the request uses other wording. '
           'The robot searches automatically. Ignore instance numbers.\nAvailable routines:\n'+'\n'.join(sorted(bank))+
           '\nPublic game names: '+', '.join(sorted(lib.vocabulary()))+
           '\nUse this exact syntax on one line, without commentary: routine | object | destination')
    if near:
        intro+='\nEarlier examples:\n'+'\n'.join('Request: '+r['q']+'\nCall: '+r['call']for r in near)
    return intro+'\nVisible places: '+', '.join(x['places'])+'\nRequest: '+x['q']+'\nCall:'
def actions(g):
    assert g['approved']and g['steps']
    past=[]
    for j,z in enumerate(g['steps']):
        assert set(z)=={'cmd','obs','menu','legal'}
        assert z['legal']==int(z['cmd']in z['menu'])
        yield g['case']+'_'+str(j),direct(g['q'],z['obs'],z['menu'],past),z['cmd']
        past.append(z)
def unit(g,bank):
    p=lib.bind(g,bank)
    if p:
        return dict(key=g['case'],q=g['q'],places=data.scene(g['steps'][0]['obs']),call=lib.emit(p))
def encoded(tr,examples):
    result={};it=iter(examples)
    while (batch:=list(itertools.islice(it,256))):
        for row in tokenize(tr,batch):
            k,x,y=row
            assert k not in result and 0<len(x)<3400 and 0<len(y)<=24
            result[k]=row
    return result
def costs(rows,bs,rep):
    charge=collections.Counter()
    for batch in bs:charge.update(t.batchcost([rows[k]for k in batch]))
    assert charge['n']==rep['slots']*2
    return dict(rep,steps=len(bs),order=hx(bs),inputs=charge['inp'],outputs=charge['out'],padded=charge['padded'])
def prepare(tr,a):
    parts=prefix()
    if a.v=='D':
        stages=[[dict(key=g['case'])for g in b if g['approved']]for b in parts]
        sizes={g['case']:len(g['steps'])for b in parts for g in b if g['approved']}
        rows=encoded(tr,(v for b in parts for g in b if g['approved']for v in actions(g)))
        assert len(sizes)==sum(g['approved']for b in parts for g in b) and len(rows)==sum(sizes.values())
        raw=[full.order(stages,i,'A',sizes)for i in range(7)]
    else:
        bank=lib.learn(parts[0]);assert len(bank)==3
        stages=[[v for g in b if(v:=unit(g,bank))]for b in parts]
        rows=encoded(tr,((z['key'],message(z,bank),z['call'])for b in stages for z in b))
        assert len(rows)==sum(map(len,stages))
        raw=[data.schedule(stages,i)for i in range(7)]
    schedule=[batches for batches,stats in raw]
    fees=[costs(rows,batches,stats)for batches,stats in raw]
    assert {k for stage in schedule for batch in stage for k in batch}==set(rows)
    return rows,schedule,dict(stages=fees,examples=len(rows),code=hx(rows),sources=hx(stages),prefix=hx(parts))
def test(m):
    tic=time.monotonic()
    tr=panel.FixedSize(t.tokenizer(m));allfees={}
    for v in ('C','D'):
        a=config(m,v);sig=pins(a);rows,schedule,fees=prepare(tr,a)
        assert sig==pins(a)
        allfees[v]=fees
        print('aligned',m,v,[x['slots']for x in fees['stages']],sum(x['old']for x in fees['stages']),sum(x['inputs']for x in fees['stages']),flush=True)
    tr.check()
    print('verified',put(OUT/m/'audit.json',dict(model=m,job=os.environ['SLURM_JOB_ID'],pins=sig,budgets=allfees,seconds=time.monotonic()-tic)))
def folder(a,job):return ROOT/'runs'/('cold648_'+a.m+'_'+a.v+'_'+job)
def path(d,i):return d/(str(i)+'.safetensors')
def dest(a):return OUT/a.m/a.v
def reference(a,j):
    d=folder(a,j);p=load(d/'seal.json')
    assert p['job']==j and p['pins']==pins(a)and vars(a)==load(d/'args.json')
    assert p['archive']==sha(d/'source.tar.gz') and p['trace']==sha(d/'trace.json')
    assert p['env']==sha(d/'environment.json')
    x=load(d/'environment.json')
    assert x['seed']==a.seed and x['rank']==a.rank and x['model']==load(ROOT/'env'/(a.m+'.json'))and x['target']=='full'
    return d,p
def approved(a,j):
    d,p=reference(a,j)
    z=dest(a)/j/'checked.json';r=load(z)
    assert r['job']==j and r['file']==sha(d/'seal.json') and p['charges']==r['charges']
    assert p['source']==sha(OUT/a.m/'audit.json')and p['charges'][6]['weights']==sha(path(d,6))
    return d,r['charges'],sha(z)
def run(mode,*args):
    start=time.monotonic();assert mode in ('verify','fit')
    if mode=='verify':j,*args=args
    else:j=os.environ['SLURM_JOB_ID']
    a=config(*args);sig=pins(a);d=folder(a,j)
    if mode=='fit':
        import torch
        from schoollm import save,verify
        from lmcore import now
        d.mkdir(exist_ok=False,parents=True);archive=panel.snapshot(d,sig);put(d/'args.json',vars(a))
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok
        r.reset();r.net.eval()
        assert all(torch.equal(x,y)for x,y in zip(r.params,r.initial))
        records=[]
    else:
        d,old=reference(a,j);tr=panel.FixedSize(t.tokenizer(a.m));records=load(d/'trace.json')
    source=OUT/a.m/'audit.json';root=sha(source);check=load(source)
    rows,schedule,audit=prepare(tr,a)
    assert check['model']==a.m and check['pins']==sig and check['budgets'][a.v]==audit
    print('stages',len(schedule),len(rows),sum(map(len,schedule)),round(time.monotonic()-start,1),flush=True)
    charges=[];prev='base'
    for i,order in enumerate(schedule):
        out=path(d,i)
        if mode=='fit':
            r.net.eval();before=now()
            error=verify(r,[rows[k]for k in order[0]])
            trace=t.learn(r,rows,order,a);stamp=save(r,out)
            records.append(dict(check=error,weights=stamp,seconds=now()-before,steps=trace))
        record=records[i];trace=record['steps']
        assert record['check']<.025 and record['seconds']>0 and record['weights']==sha(out)
        t.check(a,rows,order,trace)
        fee=audit['stages'][i]
        assert len(trace)==fee['steps']and sum(x['n']for x in trace)==fee['slots']*2
        for u,v in (('inp','inputs'),('out','outputs'),('padded','padded')):
            assert sum(x[u]for x in trace)==fee[v]
        charges.append(dict(start=prev,weights=record['weights'],budget=fee,seconds=record['seconds']))
        prev=record['weights']
        print(mode,a.v,i,fee['slots'],round(record['seconds'],2),round(time.monotonic()-start,2),flush=True)
    assert len(records)==len(charges)==7 and sig==pins(a)
    if mode=='fit':
        print('sealed',put(d/'seal.json',dict(job=j,archive=archive,env=sha(d/'environment.json'),trace=put(d/'trace.json',records),
              pins=sig,charges=charges,source=root,seconds=time.monotonic()-start)))
    else:
        tr.check()
        assert old['charges']==charges and old['source']==root
        print('verified',put(dest(a)/j/'checked.json',dict(validator=os.environ['SLURM_JOB_ID'],job=j,file=sha(d/'seal.json'),
                charges=charges,seconds=time.monotonic()-start)))
        assert approved(a,j)[1]==charges
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test(sys.argv[2])
    else:run(*sys.argv[1:])
