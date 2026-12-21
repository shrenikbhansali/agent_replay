"""Inference only. Sweep every row order under the original action interface."""
from cl_interface import *
from cl_delta_train import Pack,Reader,make_run,now,meta,restore,torch,argparse
import csv
from torch.nn import functional as F

@torch.no_grad()
def run(a):
    start=now()
    m,s,h,k,extent=a.model,a.seed,a.history,a.stage,a.size
    src=origin(m,s,h,k)
    track=['cl_alias','cl_interface','cl_delta_train','reload','cl_alias_screen','massive_data','cl_address',
           'cl_delta','cl_recovery','routes']
    in_files=[__file__,*[ROOT/'src'/f'{q}.py'for q in track],CHECK,
              ROOT/'notes/170_interface_pre.md',ROOT/'notes/171_rebuild_pre.md']
    dst=make_run(label(m,s,h,k,extent),a,in_files)
    old=load(src/'complete.json')
    assert old['adapter']==sha(src/'adapter/adapter_model.safetensors')
    assert (m,s,h,k)==tuple(old[key]for key in ['model','seed','convention','stage'])
    assert old['source']==SOURCE
    ref={(x['part'],x['kind']):x for x in csv.DictReader(open(CHECK))if x['seed']==str(s)}
    info=dict(model=m,seed=s,history=h,stage=k,size=extent,parent=src.name,adapter=old['adapter'],
              parenthash=sha(src/'complete.json'),proof=sha(CHECK),eval={})
    r=Reader(m,s,dst,labels=[' A',' B',' C'],target='all',rank=8,lr=1e-4)
    r.reset()
    restore(r,src)
    weight=r.net.get_output_embeddings().weight.detach().float().contiguous()
    assert torch.equal(weight[r.ids],r.weights)
    ids={}
    for c in IDS[8:]:
        row,=r.tok.encode(' '+c,add_special_tokens=False)
        ids[c]=row
    assert len(set(ids.values()))==8 and not set(ids.values())&set(r.ids)
    info.update(aliases=ids,actions=r.ids,vocabulary=weight.shape[0])
    saved={}
    def record(part,kind,rows,batch=81,full=False,hidden=False):
        begin=now()
        assert (part,kind)in ref
        pack=Pack(r,rows,batch);meta0=pack.describe()
        assert pack.fp==ref[part,kind]['fp'] and len(rows)==int(ref[part,kind]['count'])
        assert not np.any(pack.label)
        key=part+'_'+kind
        if kind=='ask':
            for j in (0,1,256,257):
                t=rows[j][0];prefix=r.tok.encode(t,add_special_tokens=False)
                for c,row in ids.items():assert r.tok.encode(t+' '+c,add_special_tokens=False)==prefix+[row]
        if kind.isnumeric():assert (np.ptp(pack.width.reshape(H,V),1)==0).all()
        if kind=='empty'and part=='test':
            info.update(gap=r.verify(next(pack.batches())[0]))
        value=[];top=[];z=[];private=[]
        r.net.eval()
        for q,_ in pack.batches():
            last=r.hidden(q)
            value.append(F.linear(last,r.weights))
            if full:
                logits=F.linear(last,weight)
                top.append(logits.argmax(1).int())
                if kind=='ask':private.append(logits[:,list(ids.values())])
            if hidden:z.append(last)
        def cat(x):
            arr=torch.cat(x).cpu().numpy()
            assert len(arr)==len(rows)and np.isfinite(arr).all()
            return arr
        out=cat(value)
        saved[key]=out
        if full:saved[key+'_top']=cat(top)
        if hidden:saved[key+'_hidden']=cat(z)
        if private:saved[key+'_alphabet']=cat(private)
        meta0.update(seconds=now()-begin)
        info['eval'][key]=meta0
        print(key,len(rows),meta0['tokens'],round(meta0['seconds'],2),flush=True)
    for part in VIEWS:
        q=public(s,part)
        record(part,'empty',empty(q),96,hidden=True)
        record(part,'ask',survey(q),96,full=True)
        if part=='test'and extent=='dev':continue
        for order in range(24 if part=='test'and extent=='all'else 1):
            record(part,str(order),menu(q,order),full=order==0)
    np.savez(dst/'obs.npz',**saved)
    info.update(seconds=now()-start,obs=sha(dst/'obs.npz'),counts=r.counts,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(dst/'complete.json',info)
    print('complete',dst.name,r.counts,info['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('history',type=int,choices=HIST);p.add_argument('--stage',default='other',choices=['warm','other'])
    p.add_argument('--size',choices=('all','dev','one'),default='all')
    run(p.parse_args())
