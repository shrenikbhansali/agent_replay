"""Train an initial archive, then consolidate yesterday's corrections under different replay assignments."""
from cl_pairtime import *
from cl_open import init_lm,Packed,check_lm,train_step,causal,decode,now,torch,json,meta
from reload import restore
from lmcore import make_run
import argparse

def pack(r,rows):
    return Packed(r,[v[0]for v in rows],[v[1]for v in rows],B)
def load(q):return json.loads(q.read_text())
def run(a):
    s,m,k=a.seed,a.model,a.method
    start=now()
    sources=[ROOT/'src'/('cl_'+v+'.py')for v in ('open','delta','world','directory','directory_scan','directory_score',
               'kairos_scan','kairos_support','kairos_select','consolidate','consolidate_score')]
    assert m in ('olmo1','olmo7') and k in KIND
    add=[ROOT/'src'/f'cl_{t}.py'for t in ('pairtime','pairtime_check','consolidate_train','address','delta_report')]
    add+=[ROOT/'notes'/f'168_pairtime_{t}.md'for t in ('pre','audit')]
    src=checkfile(s)
    audit=load(src)
    assert audit['seed']==s and audit['test']==fp(tests(s))
    out=make_run(f'pairtime_{m}_{s}_{k}',a,[__file__,src,*add,*sources,ROOT/'src/reload.py',ROOT/'notes/150_consolidate_pre.md',
                                      ROOT/'notes/150_consolidate_audit.md'])
    metrics=dict(seed=s,model=m,method=k,population=fp(selected()),source=SHA)
    assert metrics['population']==POP
    r=init_lm(m,s,out)
    if k!='warm':
        f,=ROOT.glob(f'runs/consolidate_{m}_{s}_warm_*/complete.json')
        prev=f.parent
        d=load(f)
        assert d['population']==POP and d['train']['fp']==fp(stream(s,'warm'))
        assert d['adapter']==sha(prev/'adapter/adapter_model.safetensors')
        assert load(prev/'hashes.json').items()<=load(out/'hashes.json').items()
        restore(r,prev,as_initial=True)
        metrics.update(parent=prev.name,parent_sha=sha(f))
    r.reset()
    rows=history(s,k)
    assert fp(rows)==audit['specs'][k]['sha']
    p=pack(r,rows)
    assert fp([[v[1]for v in rows[j*B:j*B+B]]for j in range(N)])==audit['ordered_targets']
    for j,(data,w,l)in enumerate(zip(p.data,audit['widths'],audit['tokens'],strict=True)):
        assert data[5]==l and data[0].shape[1]<=w
        x=data[0];extra=w-x.shape[1]
        if extra>0:p.data[j]=(torch.nn.functional.pad(x,(0,extra),value=r.tok.pad_token_id),*data[1:])
    p.longest=max(audit['widths']);p.padded=sum(audit['widths'])*B
    assert p.padded==sum(v[0].numel()for v in p.data)
    metrics['train']=dict(fp=fp(rows),**p.describe())
    metrics.update(early={},plan=sha(src),spec=audit['specs'][k])
    assert p.size==B*N and len(p.data)==N
    print(k,metrics['train'],now()-start,flush=True)
    ck=pack(r,stream(s,'warm')[:B]).data[0]
    metrics['check']=check_lm(r,ck)
    if k!='warm':
        discrepancy=float(np.max(abs(np.array(metrics['check']['initial'])-d['saved'])))
        print('reload',discrepancy,flush=True)
        assert discrepancy<.2
        metrics['reload']=discrepancy
    trace=[]
    probes_now=[v['text']for v in horizon(s)]
    measure_s=0.
    begin=now()
    for i,b in enumerate(p.data,1):
        trace.append(train_step(r,lambda:causal(r,b)[0].mean()))
        if i==1 or i%128==0:print('step',i,torch.stack(trace[-128:]).mean(0).cpu().tolist(),now()-begin,flush=True)
        if i%SPAN==0 and i<N:
            b0=now()
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                pred,stat=decode(r,probes_now,batch=64,limit=48)
            file=out/f'cycle_{i//SPAN}.json'
            meta(file,pred)
            metrics['early'][str(i//SPAN)]=dict(sha=sha(file),stats=stat)
            measure_s+=now()-b0
    metrics['train_s']=now()-begin-measure_s
    metrics['check_s']=measure_s
    assert r.counts['steps']==N and r.counts['train']==p.real and r.counts['train_padded']==p.padded
    arr=torch.stack(trace).cpu().numpy()
    assert np.isfinite(arr).all()
    np.save(out/'curve.npy',arr)
    r.net.eval()
    with torch.no_grad():metrics['saved']=causal(r,ck,'eval')[0].cpu().tolist()
    r.save(out/'adapter')
    metrics.update(curve=sha(out/'curve.npy'),adapter=sha(out/'adapter'/'adapter_model.safetensors'))
    meta(out/'trained.json',metrics)
    print('trained',metrics['adapter'],now()-start,flush=True)
    del p
    t=now()
    probes=tests(s)
    questions=[v['text']for v in probes]
    result,cost=decode(r,questions,batch=60,limit=48)
    meta(out/'answers.json',result)
    scores=means(s,k,result['words'])
    metrics['eval']=dict(prompt=fp(questions),reference=fp(references(s,k)),items=fp(probes),scores=scores,
                                       sha=sha(out/'answers.json'),stats=cost,seconds=now()-t)
    for style in STYLES:
        print(k,style,{h:round(100*v,1)for h,v in scores[style+'_direct'].items()},flush=True)
    if k!='warm':assert d['eval']['prompt']==metrics['eval']['prompt']and d['eval']['items']==metrics['eval']['items']
    metrics.update(total_s=now()-start,counts=r.counts,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(out/'complete.json',metrics)
    print('complete',out.name,metrics['total_s'],metrics['peak_mib'],r.counts,cost['truncated'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('seed',type=int);p.add_argument('method',choices=KIND)
    run(p.parse_args())
