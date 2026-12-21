"""One public LM query produces a call. Seal every prediction before evaluating an argument."""
import sqlite3,sys,time,os,collections,math
import fit598 as fits
from fit598 import ROOT,Path,hx,sha,put,load,panel,NS,t,lang,lib,own,data
import generate526 as gen
OUT=ROOT/'results/program/599'
CAP=24
def config(m,job,language):
    assert language in ('0','1','2','T')and job.isdigit()
    a=fits.options(m);a.fit=job;a.language=language
    return a
def folder(a,job):return ROOT/'runs'/('ask599_'+a.m+'_'+a.fit+'_'+a.language+'_'+job)
def dest(a):return OUT/a.m/a.fit/a.language
def pins(m):
    v=fits.pins(m)
    for p in (Path(__file__),Path(fits.__file__),Path(gen.__file__)):
        v['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return v
def endpoint(v):return 0 if v in 'BW'else 6
def store(stages,stop):
    return sum(stages[:stop+1],[])[-96:]
def requests(a):
    if a.language=='0':return data.evaluation(),sha(data.OUT/'requests.json')
    # Collect secondary assignments separately. The primary cache contains one version only.
    from second600 import public
    return public(a.language)
def forward(a,bank,prompts,stages,v,i,tr,r=None,prior=None):
    assert (r is None)!=(prior is None)
    examples=store(stages,i)
    assert not {q['key']for q in prompts}&{s['key']for s in examples}
    raw={};digest={};report={}
    for p in (0,3):
        k=v+str(i)+'_'+str(p)
        nearest={q['key']:data.neighbors(q['q'],examples,p)if p else []for q in prompts}
        queries={q['key']:data.message(q,bank,nearest[q['key']])for q in prompts}
        assert len(queries)==len(prompts)==120 and all(len(y)==p for y in nearest.values())
        digest[k]=hx([queries,{x:[s['key']for s in seq]for x,seq in nearest.items()}])
        if r is not None:
            raw[k]=gen.greedy(r,queries,cap=CAP,budget=22528)
        else:
            raw[k]=prior[k]
            assert set(queries)==set(raw[k])
            for key in queries:gen.check(tr,queries[key],raw[k][key],CAP)
        report[k]={s:sum(v[s]for v in raw[k].values())for s in ('tokens','padded','decwidth')}
        report[k].update(decoded=sum(len(v['seq'])for v in raw[k].values()),n=len(queries))
    return raw,digest,report
def active(v,a,d,reports,r):
    if r is not None:
        from schoollm import loadweights
        if v=='B':
            import torch
            r.reset();assert all(torch.equal(x,y)for x,y in zip(r.params,r.initial))
        r.net.eval()
    if v=='B':return 'base'
    k=fits.name(v,endpoint(v));p=fits.path(d,v,endpoint(v))
    assert reports[k]['weights']==sha(p)
    if r is not None:loadweights(r,p)
    return reports[k]['weights']
def ref(a,job):
    d=folder(a,job)
    doc=load(d/'sealed.json')
    assert doc['job']==job and load(d/'args.json')==vars(a)and doc['pins']==pins(a.m)
    assert doc['code']==sha(d/'source.tar.gz')and doc['env']==sha(d/'environment.json')and doc['out']==sha(d/'outputs.json')
    env=load(d/'environment.json')
    assert env['seed']==a.seed and env['model']==load(ROOT/'env'/(a.m+'.json'))and env['target']=='full' and env['rank']==a.rank
    return d,doc
def verified(a):
    loc=dest(a);link=loc/'checked.json';record=load(link)
    d,doc=ref(a,record['job'])
    assert record['seal']==sha(d/'sealed.json')and record['args']==vars(a)
    assert doc['actor']==fits.access(a.m,a.fit)[2]and record['decoded']==sha(loc/'lines.json')
    return load(loc/'lines.json'),sha(link)
def run(mode,*args):
    assert mode in ('ask','verify')
    start=time.monotonic()
    if mode=='verify':job,*args=args
    else:job=os.environ['SLURM_JOB_ID']
    a=config(*args);sig=pins(a.m)
    bank,history=data.verified()
    d,reports,stamp=fits.access(a.m,a.fit)
    prompts,key=requests(a)
    assert len(set(q['key']for q in prompts))==120
    out=folder(a,job);raw={};digest={};report={};sources={}
    if mode=='ask':
        import torch
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        out.mkdir(parents=True,exist_ok=False);pack=panel.snapshot(out,sig);put(out/'args.json',vars(a))
        r=t.actor(a.m,out,a.seed,a.lr);tr=r.tok
        prior=None
    else:
        out,doc=ref(a,job)
        assert doc['actor']==stamp and doc['prompts']==key
        prior=load(out/'outputs.json')
        r=None;tr=panel.FixedSize(t.tokenizer(a.m))
    for v in data.ALL:
        sources[v]=active(v,a,d,reports,r)
        stages=data.training(history,a.m,v);i=endpoint(v)
        if v!='B':assert reports[fits.name(v,i)]['history']==hx(stages)
        values,keys,charges=forward(a,bank,prompts,stages,v,i,tr,r,prior)
        raw.update(values);digest.update(keys);report.update(charges)
        print(mode,v,len(values)*120,round(time.monotonic()-start,2),flush=True)
    assert len(raw)==len(digest)==len(report)==12 and sig==pins(a.m)
    if mode=='ask':
        print('sealed',put(out/'sealed.json',dict(job=job,code=pack,env=sha(out/'environment.json'),pins=sig,actor=stamp,
              sources=sources,requests=digest,bills=report,prompts=key,out=put(out/'outputs.json',raw),seconds=time.monotonic()-start)))
    else:
        assert prior==raw and doc['bills']==report and doc['sources']==sources and doc['requests']==digest
        tr.check()
        lines={}
        for v in data.ALL:
            for n in (0,3):
                z=raw[v+str(endpoint(v))+'_'+str(n)]
                lines[v+str(n)]={k:dict(text=gen.decoded(tr,item),inputs=item['tokens'],outputs=len(item['seq']))for k,item in z.items()}
        tr.check()
        dest(a).mkdir(parents=True,exist_ok=False)
        print('verified',put(dest(a)/'checked.json',dict(job=job,validator=os.environ['SLURM_JOB_ID'],seal=sha(out/'sealed.json'),
                   decoded=put(dest(a)/'lines.json',lines),args=vars(a),time=time.monotonic()-start)))
        assert verified(a)[0]==lines
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
