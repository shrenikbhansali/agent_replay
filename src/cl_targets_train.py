"""Distill targets frozen before any updates. No old labels or evaluation observations enter training."""
from cl_targets import *
from cl_newclients_train import pack,probe,init_lm,Packed,check_lm,train_step,causal,decode,now,torch,meta,make_run,restore,argparse
def run(a):
    start=now()
    m,s,h,k=a.model,a.seed,a.history,a.arm
    assert k in VARIANTS
    paths=[__file__,ROOT/'src/cl_targets.py',ROOT/'src/cl_targets_check.py',
           ROOT/'src/cl_targets_freeze.py',ROOT/'notes/202_targets_pre.md',ROOT/'notes/202_targets_audit.md',
           base.PROOF,EVID,student_file(m,s,h,k),ROOT/'src/cl_orderset.py',ROOT/'src/cl_orderset_loss.py',
           ROOT/'src/cl_orderset_check.py',ROOT/'notes/189_sets_pre.md',ROOT/'notes/189_sets_audit.md',ROOT/'src/cl_return.py',ROOT/'src/cl_return_check.py',
           ROOT/'notes/185_return_pre.md',ROOT/'notes/185_return_audit.md',
           ROOT/'src/cl_newclients_train.py',prior.PROOF,ROOT/'src/cl_newclients.py',ROOT/'src/cl_newclients_check.py',ROOT/'src/cl_travel_train.py',
           ROOT/'notes/181_clients_pre.md',ROOT/'notes/181_clients_audit.md',original.PROOF,PROOF,ROOT/'env/cl_travel.json',
           *[ROOT/'src'/f'{v}.py'for v in ('cl_travel','cl_travel_check','cl_travel_screen','cl_delta','routes',
                                         'cl_open','reload','cl_travel_tokens')],
           *[ROOT/'notes'/f'{v}.md'for v in ('172_travel_screen','173_preferences_pre','173_protocol','173_audit')]]
    dst=make_run(runlabel(m,s,h,k),a,paths)
    ref=proof(s,h,k)
    rows=training(s,h,k)
    assert ref['train']==fp(rows) and sha(FEED)==ref['corpus']and len(rows)==int(ref['rows'])
    r=init_lm(m,s,dst)
    d=dict(model=m,seed=s,h=h,arm=k,proof=sha(PROOF),corpus=sha(FEED))
    if k!='warm':
        prv=locate(m,s,h,'batch');metadata=load(prv/'complete.json')
        assert (m,s,h,'batch')==tuple(metadata[t]for t in ('model','seed','h','arm'))
        assert load(prv/'hashes.json').items()<=load(dst/'hashes.json').items()
        assert metadata['adapter']==sha(prv/'adapter/adapter_model.safetensors')
        restore(r,prv,as_initial=True)
        d.update(parent=prv.name,parent_sha=sha(prv/'complete.json'))
    r.reset()
    ck=pack(r,rows[:TOTAL]).data[0]
    d['check']=check_lm(r,ck)
    # reload.restore checks every adapter tensor exactly. No historical prompt for this test.
    d['exact_restore']=True
    p=Packed(r,[row[0]for row in rows],[row[1]for row in rows],len(rows)//N)
    assert len(p.data)==N
    d['train']=dict(fp=fp(rows),**p.describe())
    print('begin',k,d['train'],now()-start,flush=True)
    assert p.fp==ref['encoded'] and p.real==int(ref['tokens'])
    targets,record=storefile(m,s,h,k)
    assert record['parent']==d['parent'] and record['parent_sha']==d['parent_sha']
    assert record['meal']==fp(base.stream(s))
    d.update(target=record['target'],evidence=record['evidence'],collection=sha(EVID))
    teacher=torch.tensor(targets,device='cuda',dtype=torch.float32)
    t=now();trace=[]
    for step,b in enumerate(p.data,1):
        def closure():
            logp=-causal(r,b,part='train')[0]*b[4]
            return loss(logp,teacher[step-1])
        trace.append(train_step(r,closure))
        if step%64==0:print(step,torch.stack(trace[-64:]).mean(0).tolist(),now()-t,flush=True)
    d['train_s']=now()-t
    assert r.counts['steps']==N and r.counts['train']==p.real and r.counts['train_padded']==p.padded
    arr=torch.stack(trace).cpu().numpy()
    assert arr.shape==(N,2)and np.isfinite(arr).all()
    np.save(dst/'curve.npy',arr)
    del p
    r.net.eval()
    with torch.no_grad():d['saved']=causal(r,ck,'eval')[0].cpu().tolist()
    r.save(dst/'adapter')
    d.update(curve=sha(dst/'curve.npy'),adapter=sha(dst/'adapter/adapter_model.safetensors'))
    meta(dst/'trained.json',d)
    print('trained',dst.name,now()-start,flush=True)
    rows=tests(s)
    assert fp(rows)==ref['eval']
    t=now()
    text=[x['request']for x in rows]
    pred,cost=decode(r,text,batch=64,limit=40)
    eos=r.tok.eos_token_id
    assert cost['truncated']==sum(eos not in a for a in pred['ids'])
    meta(dst/'answers.json',pred)
    d.update(prompts=fp(text),eval=fp(rows),generated=cost,eos=eos,answers=sha(dst/'answers.json'),decode_s=now()-t)
    print('decoded',cost,d['decode_s'],flush=True)
    t=now()
    scores,details=probe(r,rows)
    np.savez(dst/'scores.npz',**scores)
    d.update(scores=sha(dst/'scores.npz'),scoring=details,probe_s=now()-t,
             seconds=now()-start,counts=r.counts,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(dst/'complete.json',d)
    print('complete',dst.name,d['seconds'],r.counts,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('history',type=int,choices=(0,1));p.add_argument('arm',choices=VARIANTS)
    run(p.parse_args())
