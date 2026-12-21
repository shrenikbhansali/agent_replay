"""Collect two interventional views of a single-function request, excluding evaluator information."""
import argparse,json
import torch
from api_data import ROOT,fn,read,sha
from api_prompts import encode
from lmcore import make_run,meta,seed_all,now
from solver_collect import init,batches,decode
def generate(a,tok,net,dst,requests):
    stats=dict(prompts=0,input=0,output=0,truncated=0,padding=0,batches=0)
    before=now()
    net.config.use_cache=True
    net.eval()
    file=dst/'calls.jsonl'
    with file.open('x')as fh:
        for label,reqs in requests:
            rows=sorted(zip([k for k,x in reqs],encode(tok,[x for _,x in reqs])),key=lambda v:len(v[1]))
            for batch in batches(rows,a.batch,a.toks,a.limit):
                stats['batches']+=1
                for k,d in decode(net,tok,batch,a.limit):
                    stats['prompts']+=1;stats['input']+=d['inp']
                    stats['output']+=len(d['ids']);stats['truncated']+=int(not d['eos'])
                    stats['padding']+=d['padding']
                    print(json.dumps(dict(uid=k,policy=label,**d),ensure_ascii=False),file=fh)
                fh.flush()
                if stats['batches']%20==0:print('progress',label,stats,round(now()-before,2),flush=True)
            print('done',label,len(rows),round(now()-before,2),flush=True)
    stats.update(seconds=now()-before,file=sha(file),device=torch.cuda.get_device_name(),
                 peak=int(torch.cuda.max_memory_allocated()/2**20))
    return stats
def run(a):
    assert 0<=a.part<a.total
    seed_all(a.seed)
    f=fn('train','tasks');g=fn('train','pages')
    data=read(f);pages=read(g);keys=list(data)[a.part::a.total]
    tag=f'api265_{a.model}_{a.part}of{a.total}'
    dst=make_run(tag,a,[__file__,ROOT/'env'/f'{a.model}.json',ROOT/'notes/265_calls_pre.md',
        *[ROOT/'src'/f'{p}.py'for p in ('api_data','api_prompts','solver_collect')]])
    tok,base,_=init(a.model)
    print('start',a.model,a.part,len(keys),tok.eos_token_id,flush=True)
    requests=[]
    for mode in ('page','bare'):
        reqs=[]
        for u in keys:
            x=data[u];k=x['name']
            reqs.append((u,(x['q'],k,pages[k]if mode=='page'else None)))
        requests.append((mode,reqs))
    result=generate(a,tok,base,dst,requests)
    result.update(tasks=sha(f),pages=sha(g))
    assert result['prompts']==len(keys)*2
    print('complete',result)
    meta(dst/'done.json',result)
def arguments(p):
    p.add_argument('--seed',type=int,default=265)
    p.add_argument('--batch',type=int,default=80)
    p.add_argument('--toks',type=int,default=32768)
    p.add_argument('--limit',type=int,default=128)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['olmo1','olmo7'])
    p.add_argument('part',type=int)
    p.add_argument('total',type=int)
    arguments(p)
    run(p.parse_args())
