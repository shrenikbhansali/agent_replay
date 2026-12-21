"""A matched-control experiment. Every training output token was approved in the original history."""
from board475 import ROOT,DOC,OUT,TRAIN,load,sha,write,read,files as corpus_files,batches,corpus
from gen469 import requests
from board469 import DOC as LOCAL,load as local
from board466 import DOC as LANG,load as language
from refresh import TASKS,get
from moresamples import SEEDS
from types import SimpleNamespace as NS
from pathlib import Path
import sys,os,math
def files():
    return corpus_files()+[Path(__file__),DOC,LOCAL,LANG,TASKS,ROOT/'env/olmo7.json']+[ROOT/'src'/(n+'.py')for n in (
      'lmcore','skill_prior','sql_write','board469','board466','gen469','moresamples','rep373')]
def params(v,k):
    k=int(k)
    assert len(v)==1 and v in TRAIN and k in SEEDS
    return NS(k=k,v=v,model='olmo7',batch=16,peak=1e-4,steps=144,rank=8,limit=160)
def tag(a):return f'paired475_{a.v}_{a.k}'
def evaluations():
    yield 'local',requests(local()),40,24576
    y=language()
    yield 'language',[(u,y['rows'][u]['prompts']['N0'])for u in y['ids']],48,24576
    panel=get(TASKS)
    yield 'source',[(u,panel['panel'][u]['M'])for u in panel['dev']],48,24576
def check(doc,a,steps,stats,data):
    from schoollm import adjust
    assert steps==batches(a.k,2271,144,16)and len(stats)==len(steps)==144
    expected=doc['costs'][a.v][str(a.k)]
    totals=[sum(t[key]for t in stats)for key in ('input','output','padded')]
    assert expected==totals,(expected,totals)
    for j,(i,t)in enumerate(zip(steps,stats)):
        assert t['lr']==adjust(j,len(stats),a.peak)and math.isfinite(t['grad'])and 0<t['loss']<100
        assert t['input']==sum(len(data[o][1])for o in i)
        assert t['output']==sum(len(data[o][2])for o in i)
def run(v,k):
    import torch
    from lmcore import make_run,meta,now
    from schoollm import save,verify,teach,decode
    from skill_prior import get_reader
    torch.backends.cuda.enable_cudnn_sdp(False);torch.set_num_threads(3)
    a=params(v,k);t=now();doc=load()
    d=make_run(tag(a),a,files())
    r=get_reader(a.model,a.k,d,lr=a.peak)
    assert r.decoder is r.net.get_base_model().model
    r.reset()
    data=corpus(r.tok,doc,v)
    steps=batches(a.k,len(data),a.steps,a.batch)
    receipt=dict(job=os.environ['SLURM_JOB_ID'],inputs=sha(DOC),setup=now()-t,begin=verify(r,data),routes={})
    hist=teach(r,data,steps,a.peak)
    check(doc,a,steps,hist,data)
    receipt.update(end=verify(r,data),adapter=save(r,d/'adapter.safetensors'),
                   trace=write(d/'train.json',dict(steps=steps,stats=hist)),train=now()-t,peak=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'trained.json',receipt)
    print('trained',receipt,flush=True)
    for view,req,budget,tokens in evaluations():
        path=d/(view+'.jsonl')
        cost=decode(r,req,path,budget,tokens,a.limit)
        receipt['routes'][view]=dict(cost=cost,output=sha(path))
        print('generated',view,cost,round(now()-t,2),flush=True)
    receipt.update(wall=now()-t)
    meta(d/'complete.json',receipt)
    print('done',tag(a),receipt['wall'])
if __name__=='__main__':run(*sys.argv[1:])
