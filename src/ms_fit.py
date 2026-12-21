"""Fit multilingual updates with no access to held-out model responses, note 97."""
from ms import *
from lmcore import Reader,make_run,now,meta
import torch,argparse,reload

def schedule(d,seed):
    first=d[f'index_0_{seed}'].reshape(480,16)
    second=d[f'index_1_{seed}'].reshape(256,16)
    third=d[f'replay_{seed}'].reshape(256,4)
    assert np.all(np.isin(third,first))
    assert len(np.unique(np.r_[first,second]))==(480+256)*16
    assert len(np.unique(third))==1024
    return first,second,np.c_[second,third]


class Train:
    def __init__(self,args):
        decisions()
        assert digest(PREP)==args.signature
        prep=load(PREP);assert prep['protocol']==digest(NOTE)
        for p,h in prep['code'].items():assert digest(ROOT/'src'/p)==h
        self.sid=args.sid
        self.task,self.model,self.seed=STREAMS[self.sid]
        assert digest(ROOT/f'env/{self.model}.json')==prep['models'][self.model]
        self.out=make_run(fitname(self.sid),args,[NOTE,PREP,*[ROOT/'src'/p for p in FIT_SRC]])
        d=self.d=taskdata(self.sid,'train',prep)
        self.r=Reader(self.model,self.seed,self.out,labels=options(self.model,self.task),target='all',rank=8,lr=1.e-4)
        assert gpu(self.sid).lower() in self.r.device.lower()
        self.r.reset()
        assert d['letters'].tolist()==self.r.ids
        text=prefix(self.task)+'coffee'+SUFFIX
        enc=lambda txt:self.r.tok.encode(txt,add_special_tokens=False)
        for i,j in enumerate(self.r.ids):
            assert enc(text+' '+string.ascii_uppercase[i])==enc(text)+[j]
        self.first,self.second,self.third=schedule(d,self.seed)
        self.report=dict(**identifiers(self.sid),data=args.signature,model_info=prep['models'][self.model],
                         device=self.r.device,adapters={},parts={},readout=self.r.verify(self.batch(self.first[0,:2])),
                         setup=self.r.setup)
        self.initial=self.r.initial

    def batch(self,ids):
        lengths=self.d['length'][ids]
        arr=self.d['x'][ids,:int(lengths.max())]
        return torch.as_tensor(arr,device='cuda',dtype=torch.long),torch.as_tensor(lengths-1,device='cuda',dtype=torch.long),int(lengths.sum())

    def save(self,snap):
        p=self.out/snap
        p.mkdir()
        self.r.save(p/'adapter')
        self.report['adapters'][snap]=digest(p/'adapter/adapter_model.safetensors')
        print('stored',snap,self.report['adapters'][snap])

    def run(self,tag,batches):
        r=self.r
        if tag!='old':
            reload.restore(r,self.out/'old',as_initial=True)
            r.reset()
        for k in r.counts:r.counts[k]=0
        start=now();loss=[]
        for i,idx in enumerate(batches):
            y=self.d['key'][idx]
            assert y.min()>=0 and y.max()<len(r.ids)
            loss.append(r.step(self.batch(idx),torch.as_tensor(y,device='cuda',dtype=torch.long)))
            if tag=='old' and i==119:self.save('early')
            if (i+1)%64==0 or i+1==len(batches):
                v=torch.stack(loss[-64:]).mean(0).cpu().tolist()
                print(tag,'step',i+1,'average loss, norm',v,'elapsed',round(now()-start,2))
        elapsed=now()-start
        self.save(tag)
        values=torch.stack(loss).cpu().numpy()
        assert np.isfinite(values).all()
        assert r.counts['steps']==len(batches)
        f=self.out/tag/'summary.npz'
        np.savez(f,examples=batches,values=values)
        self.report['parts'][tag]=dict(n=int(batches.size),seconds=elapsed,optimizer=digest(f),
                     maxmemory=int(torch.cuda.max_memory_allocated()),**r.counts)
        meta(self.out/tag/'summary.json',self.report['parts'][tag])

    def fit(self):
        self.run('old',self.first)
        self.run('sequential',self.second)
        self.run('rehearsal',self.third)
        assert set(self.report['adapters'])==set(SNAPS) and len(set(self.report['adapters'].values()))==4
        self.report['code']=digest(self.out/'hashes.json')
        print('complete',stamp(self.out/'complete.json',self.report))

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('sid',type=int)
    arg.add_argument('signature')
    Train(arg.parse_args()).fit()
