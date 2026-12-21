"""Forecast exact reproduction on previous decisions with an earlier actor and no runtime assistance."""
import sqlite3,os,sys,time,math
import read536 as parser
import collect548 as source
import practice535 as t
from practice535 import ROOT,Path,NS,sha,hx,put,load,json
from read536 import core
from schoollm import tokenize,stepsizes,pack
PLAN=ROOT/'notes/550_pre.md'
OUT=ROOT/'results/program/550'
def config(m,v,draw,trained):
    return core.options('home',m,v,draw,trained,'P')
def tag(a):return 'shadow550_'+a.m+'_'+a.v+'_'+a.draw
def files(m):
    return [Path(__file__),PLAN,ROOT/'src/collect548.py',source.NOTE,ROOT/'src/timeline547.py',
            source.frame.DOC,source.frame.FILE,*parser.files(m)]
def pins(m):
    fs=files(m)
    assert len(set(p.name for p in fs))==len(fs)
    return {p.name:sha(p)for p in fs}
def states(tr,d,examples):
    for i,g in enumerate(examples):
        past=[]
        assert g['approved']and g['steps']
        for j,r in enumerate(g['steps']):
            q=g['goal'];obs=r['obs'];menu=r['menu'];cmd=r['cmd']
            state=core.state(obs,menu,0,False)
            text=t.question(tr,d,q,obs,menu,past)
            k=[g['case'],j]
            yield (hx(k),text,cmd),core.limit(d,state),(q,state,past)
            past=[*past,dict(obs=obs,menu=menu,cmd=cmd)]
def scoretokens(r,rows,tokens=22528):
    import torch
    import torch.nn.functional as F
    r.net.eval()
    result={};charged=0
    with torch.inference_mode():
        for group in stepsizes(sorted(rows,key=lambda z:len(z[1])+len(z[2])),tokens):
            ids,target,i,j=pack(r.tok,group)
            y=r.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
            z=r.net.get_base_model().lm_head(y[i,j])
            del y
            logits=z.float();lp=-F.cross_entropy(logits,target,reduction='none')
            arg=logits.argmax(-1)
            val=lp.cpu().tolist();tops=arg.cpu().tolist()
            start=0
            for k,x,a in group:
                end=start+len(a)
                result[k]=dict(logp=val[start:end],modes=tops[start:end],ids=hx([x,a]))
                assert len(result[k]['logp'])==len(a)>=2 and all(math.isfinite(v)and v<=0 for v in val[start:end])
                start=end
            assert start==len(val)
            charged+=ids.numel()
            del logits,z
    assert len(result)==len(rows)
    return result,charged
def report(d,tr,record,sample,xy):
    (k,msg,cmd),cap,(q,x,past)=sample
    a=record['prob'];name,inputs,targets=xy
    assert k==name==record['id'] and a['ids']==hx([inputs,targets])
    assert len(a['modes'])==len(a['logp'])==len(targets)
    assert all(math.isfinite(v)and v<=0 for v in a['logp'])and all(0<=v<len(tr)for v in a['modes'])
    generated=record['generated']
    text=core.check(tr,msg,generated,cap)
    guess=core.literal(d,x,text)
    return dict(id=k,correct=int(guess==cmd),valid=int(core.legal(d,q,x,past,guess)),
                exact=int(a['modes']==targets),content=int(a['modes'][:-1]==targets[:-1]),
                exposed=hx(guess),lp=sum(a['logp']),lp_command=sum(a['logp'][:-1]),eos=a['logp'][-1],
                n=len(targets),input=len(inputs),generated=len(generated['seq']))
def chunk(xs,n=768):
    for j in range(0,len(xs),n):yield xs[j:j+n]
def bank(d):
    rows=source.history(d)
    ref=sha(source.folder(d,'T','I')/'verified.json')
    return [g for g in rows if g['approved']],ref
def run(*args):
    parser.prepare()
    from lmcore import make_run,now
    from schoollm import verify,loadweights
    import torch
    torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
    a=config(*args);scr=pins(a.m);tic=now();job=os.environ['SLURM_JOB_ID']
    dest=make_run(tag(a),a,files(a.m));r=t.actor(a.m,dest,a.seed,.0001)
    path,origin=core.weights(a,r.tok)
    if path:loadweights(r,path)
    r.net.eval();call=core.modelcall(r)
    earned={}
    for d in ('grid','home','shop'):
        cases,source_pin=bank(d)
        started=now();n=0;compute=0
        filename=dest/(d+'.jsonl')
        with filename.open('x')as f:
            for part in chunk(list(states(r.tok,d,cases))):
                xy=tokenize(r.tok,[x[0]for x in part])
                if n==0:verify(r,xy[:12])
                scores,cost=scoretokens(r,xy);compute+=cost
                req={z[0]:(z[1],cap)for z,cap,state in part}
                predictions=call(req,0)
                for current,row in zip(part,xy):
                    k=current[0][0]
                    event=dict(id=k,prob=scores[k],generated=predictions[k][0])
                    report(d,r.tok,event,current,row)
                    print(json.dumps(event,separators=(',',':'),allow_nan=False),file=f)
                n+=len(part);f.flush()
                print('marked',d,n,compute,round(now()-started,1),flush=True)
        assert n==sum(len(g['steps'])for g in cases)
        earned[d]=dict(file=sha(filename),states=n,padded=compute,source=source_pin,time=now()-started)
    print('done',put(dest/'complete.json',dict(job=job,training=origin,pins=scr,results=earned,
          wall=now()-tic,peak=torch.cuda.max_memory_allocated()/2**20)))
def path(a,job):return ROOT/'runs'/(tag(a)+'_'+job)
def replay(job,*args):
    parser.prepare()
    a=config(*args);p=path(a,job);tr=t.tokenizer(a.m)
    doc=load(p/'complete.json')
    assert doc['job']==job and load(p/'args.json')==vars(a)and doc['training']==core.weights(a,tr)[1]
    assert load(p/'hashes.json')==pins(a.m)==doc['pins']
    assert all(sha(p/'code'/name)==h for name,h in doc['pins'].items())
    assert load(p/'environment.json')['model']==load(ROOT/f'env/{a.m}.json')
    out={}
    for d in ('grid','home','shop'):
        cases,proof=bank(d)
        records=doc['results'][d]
        f=p/(d+'.jsonl')
        assert records['file']==sha(f)and proof==records['source']
        values=[]
        with f.open()as src:
            for part in chunk(list(states(tr,d,cases))):
                xy=tokenize(tr,[r[0]for r in part])
                for x,row in zip(part,xy):
                    values.append(report(d,tr,json.loads(next(src)),x,row))
            assert not src.read().strip()
        assert len(values)==records['states']==len({v['id']for v in values})
        out[d]=values
        print('verified',d,len(values),*[sum(v[k]for v in values)for k in ('correct','valid','exact','content','input','generated')],flush=True)
    target=OUT/a.m/(a.v+a.draw);target.mkdir(exist_ok=False,parents=True)
    print('done',put(target/'verify.json',dict(proof=sha(p/'complete.json'),origin=job,job=os.environ['SLURM_JOB_ID'],
        code=sha(Path(__file__)),records=put(target/'values.json',out))))
if __name__=='__main__':
    os.umask(0o077);{'score':run,'verify':replay}[sys.argv[1]](*sys.argv[2:])
