"""Check and compare customer-to-customer learning from approval bits alone."""
from cl_revise_engine import base,packed,sample,contextmanager,tempfile,subprocess,ctypes
from cl_revise_prior import RATES
from cl_visit import *
from cl_calls_memory import extract
from receipt_policy import PROGRAMS,Proposals,ReceiptAgent,weights
from roster_policy import render
from pathlib import Path
import argparse,csv,time
SOLVER=ROOT/'src/cl_receipt.cpp'
DIR=PANEL/'receipts'
QUAL=('blind','uniform','hedge','pooled','vote','best','best_each')
@contextmanager
def compile_solver():
    with tempfile.TemporaryDirectory()as tmp:
        path=Path(tmp)/'receipt.so'
        subprocess.run(['g++','-Wall','-O3','-std=c++17','-fPIC','-shared',str(SOLVER),'-o',str(path)],check=True)
        api=ctypes.CDLL(str(path))
        i,f=[np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS')for t in (np.int32,np.float64)]
        api.retrospective.argtypes=[ctypes.c_int]*3+[i,i,i,f,i,i,i]
        api.retrospective.restype=ctypes.c_int
        yield api

def blind_inputs(m,s,h,k):
    doc=folder(m,s,h,k)
    info=loads(doc/'complete.json')
    assert info['scores']==sha(doc/'scores.npy')and info['probes']==sha(pick(s,'probes'))
    assert [m,s,h,k]==[info[t]for t in ('model','seed','h','stage')]
    schema=fetch(s,'schema')
    names=fetch(s,'people')['primary']
    _,obs=extract(schema,fetch(s,'probes'),np.load(doc/'scores.npy',allow_pickle=False))
    indices={name:i for i,name in enumerate(names)}
    by=defaultdict(list)
    for o in obs:
        by[o['service'],indices[o['customer']]].append((o['menu'],o['logp']))
    tables=[];levels=[]
    for t in BASE:
        levels.append(list(map(len,schema[t]['options'])))
        parts=[[v for _,v in sorted(by[t,i])]for i in range(B)]
        assert np.shape(parts)==(B,4,math.prod(levels[-1]))
        tables.append(np.mean(parts,axis=1))
    return tables,levels

def reference(pub,z,levels,visit,requests,actual,track,seed):
    """No commitments to a specific expert in the batch path. Check all hypothetical costs."""
    agent=ReceiptAgent(z,levels,seed)
    calls=[]
    for q in pub['queries']:
        t=BASE.index(q['tool'])
        table=[render(pub['schema'],{BASE[t]:v},q) for v in pub['grid'][t]]
        calls.append((t,table))
    for j,i in enumerate(visit):
        agent.begin(i)
        bits=np.zeros(len(z))
        for q in requests:
            t,classes=calls[q]
            draft=agent.request(t,classes)
            approved=draft==classes[actual[i,t]]
            bits[t]+=not approved
            agent.observe(approved)
        loss=agent.finish()
        assert np.array_equal(loss,track[j,:,:len(PROGRAMS)])
        assert np.array_equal(loss[np.arange(len(z)),agent.selected],bits)
        for t,v in enumerate(agent.tables):
            x=v.x[visit[:j+1]]
            d=x.shape[1]
            y=v.labels[0,visit[:j+1]]
            estimate=np.linalg.solve(x.T@x+d*np.eye(d),x.T@y+np.eye(d)*np.sqrt(d))
            assert np.allclose(estimate,v.coef[0],rtol=0,atol=1e-8)

def evaluate(api,env,z,levels,actual,seed):
    n,b=env['visitors'].shape
    k=len(PROGRAMS)
    ne=k+2
    nt=len(z)
    r=np.random.default_rng(seed)
    scores=[Proposals(x,l,n)for x,l in zip(z,levels)]
    # Same schedule for all simulated visitors. Exposed only as current partitions to the stepper.
    rows=env['orders']
    seq=[]
    for t in range(nt):
        idx=rows[env['service'][rows]==t].reshape(n,16)
        seq.append(packed(np.concatenate([idx,-np.ones((n,1))],axis=1)))
    track=np.empty((n,b,nt,k+len(QUAL)))
    wd=np.zeros((b,nt,k))
    for j in range(b):
        i=env['visitors'][:,j]
        joint=weights(sum(s.loss for s in scores))
        for t,v in enumerate(scores):
            propose=v.offers(i)
            w=weights(v.loss)
            wd[j,t]=w.mean(0)
            widths=propose.shape[-1]
            unif=r.random((n,widths))
            # Ties ought to favor the lower-index entry as in the reference.
            borda=(widths-1)-np.argsort(np.argsort(-propose,axis=-1,kind='stable'),axis=-1,kind='stable')
            mix=np.einsum('bi,bij->bj',w,borda)
            votes=np.ascontiguousarray(np.concatenate([propose,unif[:,None],np.round(mix[:,None],10)],1))
            chosen=packed((r.random((n,1))>np.cumsum(w,1)).sum(1))
            assert chosen.max()<k
            out=np.empty((n,ne),np.int32)
            decoded=np.empty(n,np.int32)
            err=api.retrospective(n,ne,widths,seq[t],env['answers'],packed(actual[np.arange(n),i,t]),votes,chosen,out,decoded)
            assert err==0
            v.learn(decoded,out[:,:k])
            row=track[:,j,t]
            row[:,:k]=out[:,:k]
            row[:,k]=out[:,k]
            row[:,k+1]=out[:,:k].mean(1)
            row[:,k+2]=(w*out[:,:k]).sum(1)
            row[:,k+3]=(joint*out[:,:k]).sum(1)
            row[:,k+4]=out[:,k+1]
    # Per-stream hindsight policies, chosen only for reporting.
    allcost=track[:,:,:,:k]
    idx=allcost.sum((1,2)).argmin(1)
    track[:,:,:,k+5]=np.take_along_axis(allcost,idx[:,None,None,None],axis=-1)[...,0]
    ids=allcost.sum(1).argmin(-1)
    track[:,:,:,k+6]=np.take_along_axis(allcost,ids[:,None,:,None],axis=-1)[...,0]
    assert np.isfinite(track).all()
    assert np.array_equal(track[:,:,:,k+6].sum(1),allcost.sum(1).min(-1))
    assert np.array_equal(track[:,:,:,k+5].sum((1,2)),allcost.sum((1,2)).min(1))
    maxerr=np.array(env['size'])-1
    assert np.all(track<=maxerr[None,None,:,None]+1e-8)
    # Verify log-potential regret bounds (per service, eta=1).
    diff=track[:,:,:,k+2].sum(1)-allcost.sum(1).min(-1)
    assert (diff<=math.log(k)+b*(maxerr**2)/8+1e-9).all()
    return track,wd


def collect(m,seeds,label,stages):
    started=time.monotonic()
    out=DIR/(m+label)
    rows=[];times=[];learnt=[]
    manifest={p.name:sha(p)for p in [SOLVER,Path(__file__),ROOT/'notes/218_feedback_pre.md',
                  *[ROOT/'src'/(v+'.py')for v in ('cl_visit','receipt_policy','cl_revise_engine','cl_calls_memory','roster_policy')]]}
    prior=DIR.parent/'revisions'/m/'agents.csv'
    reference_cost={}
    if prior.exists():
        reference_cost={(int(v['seed']),int(v['h']),round(20*float(v['rate']))):float(v['mistakes'])
            for v in csv.DictReader(prior.open())if v['method']=='center'and int(v['held'])==0}
    with compile_solver()as api:
        for s in seeds:
            for h,k in product((0,1),stages):
                doc=folder(m,s,h,k)
                manifest[doc.name]=sha(doc/'complete.json')
                x,levels=blind_inputs(m,s,h,k)
                pub=public(s)
                env=base(s,h,pub)
                # Blinded control uses a new public derangement for every split, same across histories.
                rng=roll('218 control',s)
                perm=rng.sample(range(B),B)
                while any(i==j for i,j in enumerate(perm)):perm=rng.sample(range(B),B)
                for unit in (RATES if k=='shuffle'else [0]):
                    actual=sample(s,pub,env,unit)
                    for mode in (('aligned','permuted')if unit==0 else ('aligned',)):
                        z=[v[perm]for v in x] if mode=='permuted' else x
                        track,wd=evaluate(api,env,z,levels,actual,711+s*10+unit)
                        if (s==seeds[0] or unit==0)and k=='shuffle':
                            reference(pub,z,levels,env['visitors'][h],env['orders'][h],actual[h],track[h],s+h)
                        loss=track.sum(2)
                        assert loss.shape==(256,B,len(PROGRAMS+QUAL))
                        if k=='shuffle'and mode=='aligned'and reference_cost:
                            assert abs(loss[:,:,0].mean()-reference_cost[s,h,unit])<1e-7
                        init=dict(model=m,stage=k,mode=mode,rate=unit/20,seed=s,h=h)
                        for j,v in enumerate(PROGRAMS+QUAL):
                            ll=loss[:,:,j]
                            rows.append(dict(**init,method=v,mistakes=ll.mean(),early=ll[:,:10].mean(),late=ll[:,10:].mean(),
                                vs_center=(loss[:,:,0]-ll).mean(),vs_freq=(loss[:,:,4]-ll).mean(),
                                vs_oracle=(loss[:,:,-2]-ll).mean(),vs_service=(loss[:,:,-1]-ll).mean(),
                                early_gain=(loss[:,:10,0]-ll[:,:10]).mean(),late_gain=(loss[:,10:,0]-ll[:,10:]).mean()))
                            for pos,q in enumerate(ll.mean(0)):
                                times.append(dict(**init,method=v,pos=pos+1,mistakes=q))
                        for t,j,b in product(range(len(z)),range(len(PROGRAMS)),range(B)):
                            learnt.append(dict(**init,method=PROGRAMS[j],service=t,pos=b+1,weight=wd[b,t,j]))
                print(m,s,h,k,round(time.monotonic()-started,1),flush=True)
    ids=['model','stage','mode','rate','method']
    vals='mistakes early late vs_center vs_freq vs_oracle vs_service early_gain late_gain'.split()
    split=list(grouped(rows,ids+['seed'],vals))
    save(out/'agents.csv',rows)
    save(out/'splits.csv',split)
    save(out/'mean.csv',list(grouped(split,ids,vals,True)))
    save(out/'trajectory.csv',list(grouped(times,ids+['pos'],['mistakes'])))
    save(out/'weights.csv',list(grouped(learnt,ids+['pos','service'],['weight'])))
    manifest.update({p.name:sha(p)for p in out.glob('*.csv')})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=1))
    print('complete',len(rows),'cases',out,round(time.monotonic()-started,2))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('model',choices=('olmo7','olmo1','olmo7full','olmo1full'))
    cli.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    cli.add_argument('--stages',nargs='+',choices=MEASURE,default=MEASURE)
    cli.add_argument('--label',default='')
    a=cli.parse_args()
    assert a.label or (tuple(a.seeds)==SEEDS and tuple(a.stages)==MEASURE)
    collect(a.model,a.seeds,a.label,a.stages)

