"""Closed learner receipts, independent simulator replay and release of one chronological training packet."""
import sqlite3,time,os,sys,collections
import own560 as own
from own560 import live,panel,up,flow,src,DS,t,parser,ROOT,Path,load,sha,put,hx,core,json
def acquire_before(a):
    # No external teaching archive. Reopen only the chain leading to this job.
    nodes=[]
    while a.stage:
        job=a.parent;a=own.prior_args(a)
        f,p,m,proof=own.unlock(a,job)
        nodes.append(own.item(f,m,'public'))
    before={}
    for d in DS:
        rows,_,_,_=flow.init(d,a.draw)
        for z in reversed(nodes):rows.extend(flow.approved(z[d]))
        assert len(flow.index(rows))==len(rows)
        before[d]=rows
    return before
class Capture(src.Collect):
    def __call__(self,i,q,past,x,cmd,y,part):
        # Successes can include an empty or unsupported action. Keep it in context and charge it.
        if cmd:
            return super().__call__(i,q,past,x,cmd,y,part)
        assert cmd=='' and not part['legal']and part['reader']is not None
        r=self.records[i]
        if not r['steps']:r['goal']=q
        assert r['goal']==q and len(past)==len(r['steps'])
        r['steps'].append(dict(obs=x['obs'],menu=x['menu'],cmd='',role='model',legal=0))
def verified_install(a,p,meta):
    weights,old,prior,mem,block,parent=own.state(a)
    assert meta['previous']==parent and meta['before']==sha(weights)and meta['active']==hx(mem)
    if a.arm in ('S','F'):
        program=old
        assert meta['update']==hx(program)
    elif a.arm=='M':
        data=up.variables(block)[1]
        z=p/'calibration.json'
        program=up.calibrate(block,up.proxy(data,load(z)))
        assert meta['update']==hx([sha(z),hx(program)])
    else:
        path=p/'update';stamp=meta['update']
        if all(z['info']['eligible']for z in block.values()):
            computed,_=live.check.check(a,a.stage,block,old,path,stamp)
        else:
            # When a fresh pool is empty, the realized old count can exceed the usual 96.
            assert sha(path/'receipt.json')==stamp
            cert=load(path/'receipt.json')
            assert cert['previous']==hx(old)and cert['stage']==a.stage and cert['data']==hx(block)
            files={}
            for name,tag in [('pre','pre'),('post','post'),('list','policy'),('trace','trace'),('selected','selected')]:
                loc=path/(name+'.json');assert sha(loc)==cert[tag];files[name]=load(loc)
            assert sha(path/'adapter.safetensors')==cert['net']
            rows,data=up.variables(block)
            batches,res,info=up.choices(a,a.stage,rows,up.proxy(data,files['pre']),old)
            assert files['selected']==res and hx(info)==cert['tables']and len(batches)==48
            t.check(a,data,batches,files['trace'])
            computed=up.calibrate(block,up.proxy(data,files['post']))
            assert files['list']==computed
        program=old if a.arm=='K'else computed
        weights=path/'adapter.safetensors'
    assert hx(program)==meta['policy']
    return weights,program,mem
def run(job,*args):
    own.prepare();a=own.config(*args);tic=time.monotonic()
    p=own.directory(a,job);meta=load(p/'complete.json');env=load(p/'environment.json')
    assert vars(a)==load(p/'args.json')and meta['job']==job and meta['pins']==own.pins(a)
    assert env['seed']==a.seed and env['rank']==8 and env['target']=='full'and env['model']==load(ROOT/'env'/(a.m+'.json'))
    assert sha(p/'choices.jsonl')==meta['actions']and sha(p/'source.tar.gz')==meta['code']
    assert meta['n']==(400 if a.stage<6 else 0)
    weights,program,mem=verified_install(a,p,meta)
    tr=panel.FixedSize(t.tokenizer(a.m))
    aux=own.branch(a,job);aux.mkdir(parents=True,exist_ok=False)
    files={};public={};signatures={};future={};block={};stats=[];counts={}
    before=acquire_before(a)
    with (p/'choices.jsonl').open()as f:
        for d in DS if a.stage<6 else ():
            keys=src.frame.requests(d,a.order,a.stage+1)
            assert meta['log'][d]['order']==hx(keys)
            assert not set(map(hx,keys))&set(flow.index(before[d]))
            q=own.actions(d,program,mem,True)
            rows=[];start=[];charge=collections.Counter()
            with src.live(d,keys)as env:
                for _,group in core.slices(keys,d):
                    held=[]
                    for k in group:
                        domain,z=json.loads(next(f));assert domain==d and z['case']==hx(k)
                        held.append(z);start.append([z['case'],z['first'],z['mission']])
                    verify=Capture(group)
                    call=panel.validation.recorded(tr,held)
                    records=q.execute(env,group,tr,call,verify)
                    # The training collector adds exactly one role alias for a retrieved action.
                    # Its value must agree with the saved access trace, then compare the full rollout.
                    for path in records:
                        for step in path['path']:
                            if step['access']['fired']:
                                flag=step.pop('memory543')
                                assert flag==dict(applied=True)
                            else:assert 'memory543'not in step
                    assert hx(held)==hx(records)
                    rows.extend(verify.finalize(records));charge.update(panel.charge(records))
                    for k,z in zip(group,records):
                        m=panel.validation.measure(d,k,z,'H',(set(),set()))
                        m.pop('new');m.pop('unseen_success')
                        stats.append(dict(domain=d,stage=a.stage+1,**m,
                              case_actions=sum(int(v['access']['fired'])for v in z['path']),
                              lookups=sum(int(bool(v['access']['neighbors']))for v in z['path'])))
            src.finished(d,env,charge['n'],charge['decisions'],charge['ended'])
            assert len(rows)==len(keys)==charge['n']and dict(charge)==meta['log'][d]['total']
            public[d]=rows;signatures[d]=hx(start)
            replay=flow.select(d,flow.targets(before[d]),a.draw)
            snapshot=before[d][-flow.SIZE:]
            if a.arm not in ('K','F'):assert hx(snapshot)==hx(mem[d])
            if a.arm!='F':
                block[d],_,future[d]=flow.packet(d,before[d],rows,replay,snapshot,a.draw,tr,True)
            else:future[d]=mem[d]
            counts[d]=dict(n=len(keys),eligible=len(flow.targets(rows)),steps=charge['decisions'],wins=len(flow.approved(rows)))
            print('verified',d,len(keys),round(time.monotonic()-tic,1),flush=True)
        assert not f.read().strip()
    tr.check();assert len(stats)==meta['n']
    for name,x in dict(program=program,active=mem,future=future,public=public,packet=block,stats=stats).items():
        files[name]=put(aux/(name+'.json'),x)
    proof=put(aux/'closed.json',dict(job=job,validator=os.environ['SLURM_JOB_ID'],args=vars(a),
                grading=sha(Path(__file__)),report=sha(p/'complete.json'),net=sha(weights),files=files,
                seconds=time.monotonic()-tic,summary=counts,inputs=signatures))
    assert own.install(a,job)[3]==proof
    print('locked',proof)
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
