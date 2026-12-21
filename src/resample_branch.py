"""317. Resample the two trajectories with exact maximal coupling at the level of eligible requests."""
import os,sys,copy,random
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['OPENBLAS_CORETYPE']='HASWELL'
import argparse,itertools,hashlib,collections
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from agent_signals import problem
from live_data import ROOT,OUT,boards,AREACODES,sha,write,read,approved,blocks,locate,unpack
from api_bank import completed,verify
from teach_grade import verify_asset
from teach_state import ingredients
from factor307 import runfile,read as csvread
from graph_public import load,text,paths
ARMS=('UP','UL')
CHANNELS=('node','typed_tree')
def name(a):return f'branch317_{a.source}_{a.area}_{a.collection}_{a.size}_{a.seed}_{a.tag}'
def sources():return ingredients()+[ROOT/'src'/p for p in ('resample.py','resample_branch.py','factor307.py','teach_grade.py')]+[ROOT/'notes/317_archive_pre.md',ROOT/'notes/317_transfer_pre.md',ROOT/'notes/317_branch.md']
def collect(a,bs):
    # Copy only the approved training proposals. The producing agents have separate CPU audits of their entire log.
    sig={};hist={}
    for k in ARMS:
        key=runfile(a.source,a.area,k,a.collection)
        d=completed(key);done=read(d/'done.json')
        assert done['name']==key
        rep=OUT/f'eval_{key}_report.csv'
        r,=csvread(rep)
        assert d.name.endswith('_'+r['job'])
        track=OUT/f'eval_{key}_service.csv'
        checks=csvread(track)
        sig[k]=[key,sha(d/'done.json'),sha(rep),sha(track)]
        assert len(checks)==len(bs)==int(r['requests'])
        past={};hist[k]=[]
        for j,subset in enumerate(blocks(bs)):
            rec=verify_asset(d,done['stages'][j],f'stage{j}.json')
            feed=verify_asset(d,rec['feedback'],f'feedback{j}.json')
            assert list(subset)==rec['order'] and set(subset)==set(feed)
            assert rec['before']==list(past)
            new=approved(feed)
            assert set(new)=={t['uid']for t in checks if int(t['idx'])==j and int(t['passed'])}
            assert all(0<len(feed[u])<=8 for u in new)
            past.update(new)
            assert len(past)==rec['archive']
            hist[k].append(dict(past))
        assert len(past)==int(r['pool'])
    assert hist['UP'][0]==hist['UL'][0]
    return hist,sig
def index(bs,plans,mode):
    p=problem(bs,plans,mode)
    z=collections.defaultdict(list)
    for u,i,j in p.pairs:z[u].append([u,list(i),list(j)])
    return dict(z)
class Maximal:
    """Joint sampling over two discrete uniforms. Use exact integer weights on the product denominator."""
    def __init__(self,left,right):
        self.guides=[left,right]
        common=sorted(left.keys()&right.keys())
        assert common and all(left[u]==right[u]for u in common)
        self.overlap=common
        self.n=len(left);self.m=len(right)
        self.total=self.n*self.m
        self.unit=min(self.m,self.n)
        self.shared=self.unit*len(common)
        self.lists=[]
        self.expected=self.shared/self.total
        for g in self.guides:
            keys=sorted(g)
            marginal=np.full(len(g),self.total//len(g),dtype=np.int64)
            mass=np.array([self.unit if u in left and u in right else 0 for u in keys],dtype=np.int64)
            remaining=marginal-mass
            assert remaining.min()>=0 and remaining.sum()==self.total-self.shared
            self.lists.append((keys,remaining.cumsum()))
        assert abs(self.expected-len(common)/max(self.m,self.n))<1.e-15
    def choose(self,rng):
        c=int(rng.integers(self.total))
        if c<self.shared:
            u=self.overlap[c//self.unit]
            pairs=self.guides[0][u];p=pairs[int(rng.integers(len(pairs)))]
            return p,p
        out=[]
        for (keys,cdf),guide in zip(self.lists,self.guides):
            u=keys[np.searchsorted(cdf,rng.integers(self.total-self.shared),side='right')]
            options=guide[u]
            out.append(options[int(rng.integers(len(options)))])
        assert out[0][0]!=out[1][0]
        return tuple(out)
def make(a):
    area=AREACODES[a.area]
    bs=boards(area,'stream')
    hist,sig=collect(a,bs)
    plans={k:[]for k in ARMS};check=[]
    for j in range(4):
        for t,mode in enumerate(CHANNELS):
            maps=[index(bs,hist[k][j],mode)for k in ARMS]
            joint=Maximal(*maps);overlap=0
            rng=np.random.default_rng(np.random.SeedSequence([317,a.seed,j,t]))
            for i in range(12):
                draws=[joint.choose(rng)for h in range(a.pairs)]
                overlap+=sum(x==y for x,y in draws)
                for k,v in zip(ARMS,zip(*draws)):
                    plans[k].append(dict(pairs=list(v),mode=mode,step=j*24+i*2+t,kind='pair',params=[[0.,0.,.5]]*a.pairs))
            check.append(dict(idx=j,mode=mode,UP=joint.n,UL=joint.m,common=len(joint.overlap),same=overlap,
                      draws=a.pairs*12,expected=joint.expected))
    for pp in plans.values():
        pp.sort(key=lambda x:x['step'])
        assert [r['step']for r in pp]==list(range(96))
    assert plans['UP'][:24]==plans['UL'][:24]
    return dict(plans=plans,coupling=check,hashes=sig,public={p.name:sha(p)for p in paths(area)})
def learn(a):
    from lmcore import make_run,now,meta
    from skill_prior import get_reader
    from device_eval import fast
    from teach_loop import train
    import torch
    torch.use_deterministic_algorithms(True)
    tic=now()
    label=name(a)
    d=make_run(label,a,sources())
    area=AREACODES[a.area];db=load(area)
    m=make(a);sig=write(d/'histories.json',m)
    dev=boards(area,'dev')
    pts=list(locate(dev,dev))
    devtexts=[text(area,db['dev',u],*ij)for u,ij in pts]
    r=get_reader('olmo'+a.size,a.seed,d,3.e-5)
    r.check_suffix(devtexts[:3])
    logit=r.verify(r.encode(devtexts[:3]))
    arms=ARMS if (a.collection+a.seed)%2==0 else ARMS[::-1]
    report={}
    r.reset()
    t0=now()
    first=train(a,r,db,dict(batches=m['plans'][arms[0]][:24]))
    prefix_wall=now()-t0
    prefix=[v.detach().clone()for v in r.params]
    optimizer=copy.deepcopy(r.opt.state_dict())
    saved=dict(r.counts)
    rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state())
    def fingerprint():
        h=hashlib.sha256()
        for p in r.params:
            h.update(p.detach().cpu().numpy().tobytes())
            for key,value in sorted(r.opt.state[p].items()):
                h.update(key.encode());h.update(value.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    check=fingerprint()
    print('fork',label,check,prefix_wall,flush=True)
    def save(fn,x):
        np.save(d/fn,x)
        return sha(d/fn)
    for key in arms:
        r.reset()
        with torch.no_grad():
            for p,v in zip(r.params,prefix):p.copy_(v)
        r.opt.load_state_dict(copy.deepcopy(optimizer))
        r.counts=dict(saved)
        random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);torch.cuda.set_rng_state(rng[3])
        assert check==fingerprint()
        assert r.counts['steps']==24
        print('verified prefix',key,check,flush=True)
        log=[first.copy()]
        start=now()
        for j in range(1,4):
            rows=m['plans'][key][j*24:(j+1)*24]
            z=train(a,r,db,dict(batches=rows));log.append(z)
        fp=save(f'{key}_log.npy',np.concatenate(log))
        r.save(d/key)
        weights=sha(d/key/'adapter_model.safetensors')
        trainsec=now()-start+prefix_wall
        values=fast(r,devtexts,64)
        file=save(f'{key}_dev.npy',values)
        report[key]=dict(start_hash=check,sha=file,log=fp,weights=weights,counts=dict(r.counts),train=trainsec,
                     peak=torch.cuda.max_memory_allocated()/2**20,wall=now()-start+prefix_wall)
        print('trained',label,key,report[key],flush=True)
    meta(d/'done.json',dict(name=label,sig=sig,readout=logit,arms=arms,reports=report,fork=check,prefix=prefix_wall,wall=now()-tic))
    print('complete',label,round(now()-tic,2),flush=True)
def grade(a):
    from archive_graph import references,checks,score,summarize
    from factor307 import write as csvwrite
    k=name(a);d=completed(k)
    q=SimpleNamespace(**read(d/'args.json'));done=read(d/'done.json')
    assert k==name(q)==done['name'] and done['readout']<.2
    h=verify(d,['lmcore.py']+[p.name for p in sources()if p.suffix=='.py'])
    assert all(h[p.name]==sha(p)for p in sources())
    m=verify_asset(d,done['sig'],'histories.json')
    assert make(q)==m
    area=AREACODES[q.area]
    dev=boards(area,'dev')
    vals={};rep=[];first=[]
    for key in ARMS:
        sub=done['reports'][key]
        first.append(verify_asset(d,sub['log'],f'{key}_log.npy',np.load))
        assert first[-1].shape==(96,2) and np.isfinite(first[-1]).all()
        assert sub['counts']['steps']==96 and sub['start_hash']==done['fork'] and len(done['fork'])==64
        assert sha(d/key/'adapter_model.safetensors')==sub['weights']
        z=verify_asset(d,sub['sha'],f'{key}_dev.npy',np.load)
        vals[key]=unpack(dev,dev,z)
        rep.append(dict(key=key,source=q.source,area=q.area,size=q.size,collection=q.collection,seed=q.seed,
            same=sum(r['same']for r in m['coupling']),draws=sum(r['draws']for r in m['coupling']),
            expected=sum(r['expected']for r in m['coupling'])/8,wall=sub['wall'],peak=sub['peak'],**sub['counts']))
    assert np.array_equal(first[0][:24],first[1][:24])
    y=references(area,'dev',dev)
    labels=checks(dev,y);rows=[]
    for key in ARMS:
        out=score(dev,y,vals[key])
        rows.extend(dict(key=key,**lab,**t)for lab,t in zip(labels,out))
        print('result',k,key,*(round(summarize(out)[z],4)for z in ('joint','nodes','path')),flush=True)
    for suffix,tab in [('cases',rows),('cost',rep),('size',m['coupling'])]:csvwrite(OUT/(k+'_'+suffix+'.csv'),tab)
    print('validated',k,rep[0]['same'],rep[0]['draws'],round(rep[0]['expected'],4),flush=True)
def arguments():
    p=argparse.ArgumentParser()
    p.add_argument('source',choices=['1','7'])
    p.add_argument('area',choices=['m','h'])
    p.add_argument('collection',type=int)
    p.add_argument('size',choices=['1','7'])
    p.add_argument('seed',type=int);p.add_argument('tag')
    p.set_defaults(pairs=16)
    return p
if __name__=='__main__':
    p=arguments()
    if sys.argv[1]=='check':
        for spec in sys.argv[2:]:grade(p.parse_args(spec.split(',')))
    elif sys.argv[1]=='dry':
        for spec in sys.argv[2:]:
            a=p.parse_args(spec.split(','));t=make(a)
            print(name(a),[(z['common'],z['same'])for z in t['coupling']],flush=True)
    else:learn(p.parse_args())
