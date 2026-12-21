"""Train an initial archive, then consolidate yesterday's corrections under different replay assignments."""
from cl_consolidate_score import *
from cl_roles import edited,NEWARMS
import csv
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
    assert m=='olmo7' and k in NEWARMS
    add=[ROOT/'src'/f'cl_{t}.py'for t in ('roles','roles7_check','consolidate_train')]
    add+=[ROOT/'notes'/f'160_roles_{t}.md'for t in ('pre','audit')]
    add += [ROOT/'notes/167_repeat_pre.md',ROOT/'notes/167_repeat_audit.md']
    src=ROOT/'results/cl/roles7_check.csv'
    assert sha(src)=='4699560d3d16cdd79ca221897fc80798f54e7ce3f48fb35821ef6c6fa4f7fe59'
    out=make_run(f'roles_{m}_{s}_{k}',a,[__file__,src,*add,*sources,ROOT/'src/reload.py',ROOT/'notes/150_consolidate_pre.md',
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
    rows=edited(s,k)
    audit,=[item for item in csv.DictReader(open(src))if (int(item['seed']),item['method'])==(s,k)]
    assert fp(rows)==audit['sha']
    p=pack(r,rows)
    metrics['train']=dict(fp=fp(rows),**p.describe())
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
    begin=now()
    for i,b in enumerate(p.data,1):
        trace.append(train_step(r,lambda:causal(r,b)[0].mean()))
        if i==1 or i%128==0:print('step',i,torch.stack(trace[-128:]).mean(0).cpu().tolist(),now()-begin,flush=True)
    metrics['train_s']=now()-begin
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
    p.add_argument('model');p.add_argument('seed',type=int);p.add_argument('method',choices=NEWARMS)
    run(p.parse_args())
