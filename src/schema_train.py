"""Real LoRA updates and recompiled programs after each incoming group of new databases."""
import hashlib,argparse
from schema_stream import *
from skill_prior import get_reader,score
from lmcore import now,meta,make_run
import torch
def score_inputs(requests):
    arr=[]
    meta=[]
    for key,x in requests.items():
        chunk=texts(x,'fields')
        meta.append((key,len(arr),len(arr)+len(chunk),len(x['tasks']),len(x['actions'])))
        arr.extend(chunk)
    order=np.argsort([len(v)for v in arr],kind='stable')
    return [arr[i]for i in order],np.argsort(order),meta
def grid(r,pack,bs=96):
    arr,index,info=pack
    values=score(r,arr,batch=bs)[index]
    return {key:values[l:u].reshape(2,j,k).mean(0).astype(float)for key,l,u,j,k in info}
def adapt(r,log,s,j):
    samples=pool(log)
    prompt_id=hashlib.sha256()
    evidence_id=hashlib.sha256()
    track=[]
    for windows,mask,pos in draw(samples,s,j):
        prompt_id.update(json.dumps(windows).encode())
        evidence_id.update(pos.tobytes())
        mask=torch.tensor(mask,device='cuda')
        pos=torch.tensor(pos,device='cuda')
        def objective(z,_):
            p=(z[:,1]-z[:,0])[None,:].expand(mask.shape[0],-1)
            return (torch.logsumexp(p.masked_fill(~mask,-torch.inf),1)-
                    torch.logsumexp(p.masked_fill(~pos,-torch.inf),1)).mean()
        track.append(r.step(r.encode(windows),None,extra=objective))
    values=torch.stack(track).cpu().numpy()
    assert np.isfinite(values).all()
    return values,prompt_id.hexdigest(),evidence_id.hexdigest()

def run(a):
    start=now()
    m,s=a.model,a.seed
    requests=read('fields')
    spec=load(specfile(s))
    # Precompute the initial public scores once. Use only the rows asked for by the evolving policy.
    initial=scores(m)
    pack=score_inputs(requests)
    dst=make_run(f'schema239_{m}_{s}_{a.modes[0]}',a,[__file__,*(ROOT/'src'/f'{n}.py'for n in
        ['skill_prior','skill_nouns','skill_search','skill_rooms','lesson_cycle','schema_load','schema_public',
         'schema_pair','schema_stream']),ROOT/'notes/239_absorb_pre.md',specfile(s)])
    files=[public('fields'),OUT/'catalog_train.json']
    checks={k.name:sha(k)for k in files}
    env=read('catalog')
    r=get_reader(m,s,dst)
    sample=pack[0][::555]
    r.check_suffix(sample)
    chk=score(r,sample)
    result={}
    for mode in a.modes:
        before=now()
        r.reset()
        assert np.array_equal(chk,score(r,sample))
        z=initial
        log=[];hist=[]
        for j,rows in enumerate(spec['rounds']):
            phase=dst/mode/str(j+1)
            phase.mkdir(parents=True)
            scoring=initial if mode=='frozen'else z
            visits=[]
            for item in rows:
                db=item['db']
                assert db not in spec['hold']
                visits.append(episode(requests[db],env[db]['fields'],item,scoring[db],mode,s))
            log.extend(visits)
            meta(phase/'observed.json',visits)
            losses,examples,grants=adapt(r,log,s,j)
            np.save(phase/'train.npy',losses)
            assert r.counts['steps']==24*(j+1)
            z=grid(r,pack,96 if m!='olmo13' else 64)
            np.savez(phase/'values.npz',**z)
            size=r.save(phase/'adapter')
            uses=sum(len(v['trace'])for v in visits)
            hit=sum(any(v['requests'][1]in row for _,row in v['trace'])for v in visits)
            record=dict(model=m,seed=s,collector=mode,phase=j+1,visits=len(visits),calls=uses,matches=hit,
                prompts=examples,observation=grants,bytes=size,counts=r.counts.copy(),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                hashes={str(p.relative_to(phase)):sha(p) for p in phase.rglob('*')if p.is_file()and p.name!='README.md'},
                elapsed=now()-before)
            hist.append(record)
            meta(phase/'record.json',record)
            print('stage',m,s,mode,j+1,uses,hit,'loss',round(float(losses[:,0].mean()),3),
                 'seconds',round(record['elapsed'],1),flush=True)
        result[mode]=hist
        meta(dst/'progress.json',result)
    for j in range(3):
        assert len({v[j]['prompts']for v in result.values()})==1
    assert checks=={k.name:sha(k)for k in files}
    meta(dst/'complete.json',dict(model=m,seed=s,history=result,source=checks,wall=now()-start))
    print('completed',m,s,a.modes,now()-start)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=('olmo1','olmo7','olmo13'))
    p.add_argument('seed',type=int,choices=TRIALS)
    p.add_argument('modes',nargs='+',choices=MODES)
    run(p.parse_args())
