"""Train a successor on checked interactive experience. Exchange the memory at deployment."""
import sqlite3,sys,os,json,time,random,hashlib
import archive1167 as ar
from archive1167 import s,h,st,sha,hx,load,read,ROOT,put,Path
import cxlearn938 as l
OUT=ROOT/'results/program/1168'
INDEX=ar.OUT/'index.json'
PLAN=ROOT/'notes/1168_pre.md'
ARMS={'I':'memory','A':'visible','H':'hide','M':'mix','S':'show'}

def panels():
    selected,locked=st.design()
    assert locked==load(st.LOCK)
    p=h.panels()
    scenario=lambda k:str(Path(k).parent.parent)
    avoid={scenario(k)for k in p['bank']+p['probe']+s.a.sample()}
    eligible=[k for k in p['development']if scenario(k)not in avoid]
    first={}
    for k in sorted(eligible,key=lambda v:hx([1166,'game',v])):
        first.setdefault(scenario(k),k)
    later=sorted(set(first.values())-set(selected),key=lambda k:hx([1168,'later',k]))
    assert len(later)==212 and hx(sorted(map(hx,later)))==locked['later']['digest']
    assert not {h.parts(k)[1]for k in later}&{h.parts(k)[1]for k in selected}
    assert len(p['probe'])==120
    return later,p['probe']

def histories(donor,view):
    q=load(INDEX);assert q['pins']==ar.pins()
    meta=load(ar.INDEX)['runs']
    pairs={}
    for k,arm in ARMS.items():
        j,=[j for j,r in meta.items()if (r['model'],r['support'],r['arm'])==(donor,view,arm)]
        info=q['archives'][j];node=info['job']
        assert info['proof']==sha(ar.OUT/node/'checked.json')
        assert meta[j]['check']==info['source']
        pairs[k]=(j,ar.open_history(j,node))
    return pairs

def select(donor,view,log,subset):
    pairs=histories(donor,view)
    j,rr=pairs[log]
    common={x['key']for x,y in zip(pairs['I'][1],pairs['A'][1],strict=True)if x['win']and y['win']}
    if subset=='all':data=[r for r in rr if r['win']]
    else:
        assert log in ('I','A')and subset in ('common','dedup')
        data=[r for r in rr if r['key']in common]
        assert len(data)==len(common)
    assert all(z['win']for z in data)
    return j,data

def make_examples(data,dedup):
    for r in data:
        ss=r['steps'];valid=list(ar.eligible(r,dedup));assert valid
        for k in range(8):
            i=valid[(2*k+1)*len(valid)//16]
            prev=[(x['cmd'],y['obs'])for x,y in zip(ss[:i],ss[1:i+1])]
            yield r['key']+'_'+str(k),(ss[0]['obs'],prev,ss[i]['menu']),ss[i]['cmd'],i

def dataset(tk,seed,donor,view,log,subset,practice):
    if log=='skip':return [],None
    j,data=select(donor,view,log,subset)
    ex=list(make_examples(data,subset=='dedup'))
    msgs,_=s.prompts(tk,[v[1]for v in ex],practice)
    order=list(range(len(ex)));random.Random(seed).shuffle(order)
    steps=[[(ex[i][0],msgs[i],ex[i][2],1.)for i in order[u:u+8]]for u in range(0,len(ex),8)]
    xs=l.tokenize(tk,steps)
    ds=dict(collector=j,games=len(data),order=hx([ex[i][0]for i in order]),
            labels=hx([(ex[i][0],ex[i][2],ex[i][3])for i in order]),inputs=hx(xs),
            stats=l.summarize(xs),targets=len(set((key.split('_')[0],i)for key,_,_,i in ex)))
    return xs,ds

def parent_info(m,start):
    if start=='fresh':return None,None
    p=st.PARENTS[m][ARMS[start]]
    d=s.OUT/p
    check=load(d/'checked.json')
    assert check['job']==p and check['args']==[m,'115401',ARMS[start],'none','120']
    assert check['receipt']==sha(d/'complete.json')
    assert check['digests']['adapter.safetensors']==sha(d/'adapter.safetensors')
    return p,sha(d/'checked.json')

def adapter_digest(r):
    from peft import get_peft_model_state_dict
    acc=hashlib.sha256()
    for k,v in sorted(get_peft_model_state_dict(r.net).items()):
        assert str(v.dtype)=='torch.float32'
        acc.update(json.dumps([k,list(v.shape)]).encode())
        acc.update(v.detach().cpu().contiguous().numpy().tobytes())
    return acc.hexdigest()

def pins(m,parent):
    extra=[Path(__file__).resolve(),Path(st.g.__file__),Path(ar.__file__),INDEX,PLAN,ar.INDEX,st.LOCK]
    return dict(s.pins(m,'memory'),parent=parent,
                **{str(f.relative_to(ROOT)):sha(f)for f in extra})

def deploy(path,name,keys,support,r,tk):
    dest=path/(name+'.jsonl')
    check=r is None
    if check:
        expected=read(dest)
        assert len(expected)==len(keys)
    out=[]
    with h.pool(3,keys)as env, dest.open('r'if check else'x')as f:
        for j in range(0,len(keys),40):
            sub=keys[j:j+40]
            rows=s.batch(env,sub,tk,support,r,expected[j:j+40]if check else None)
            if check:assert rows==expected[j:j+40]
            else:
                for z in rows:print(json.dumps(z,separators=(',',':')),file=f)
                f.flush()
            out.extend(rows)
            print('replay'if check else 'live',name,len(out),s.metrics(out)['wins'],flush=True)
    assert [v['key']for v in out]==list(map(hx,keys))
    return s.metrics(out)

def run(args,job,check):
    m,seed,start,donor,view,log,subset,practice,rate=args
    assert start in ('fresh','I','A') and m in s.MODELS
    assert log in (*ARMS,'skip')and practice in ('none','cue')and view in ('cue','none')
    if log=='skip':assert start!='fresh'and subset=='common'and practice=='none'
    seed=int(seed);lr=float(rate);assert 0<lr<=1e-4
    if m=='qwen3':
        import qwen_panel
        qwen_panel.configure('fit')
    a,b=panels()
    p,ref=parent_info(m,start);lock=pins(m,ref)
    path=OUT/job
    targets=[('none',a,'none'),('cue',a,'cue')]
    if p:targets.append(('retention',b,'none'))
    files=['environment.json']+[name+'.jsonl'for name,_,_ in targets]
    if check:
        prev=load(path/'complete.json')
        assert prev['args']==args and prev['job']==job and prev['pins']==lock
        assert all(sha(path/k)==v for k,v in prev['digests'].items())
        tk=l.c.get_tokenizer(m);r=None
        state=prev['state']
    else:
        path.mkdir(parents=True)
        l.MODELS=tuple(set(l.MODELS+s.MODELS))
        r=l.init(m,seed,path);tk=r.tok
        if m in ('phi14','ms24'):r.budget={'phi14':2304,'ms24':2560}[m]
        if p:st.g.load_weights(r,p)
        state={'before':adapter_digest(r)}
    meta=load(path/'environment.json')
    assert meta['model']==m and meta['seed']==seed and meta['base']==load(ROOT/'env'/(m+'.json'))
    rows,ds=dataset(tk,seed,donor,view,log,subset,practice)
    if rows:
        files.append('bill.json')
        if check:bill=load(path/'bill.json')
        else:
            print('fit',args,ds,flush=True)
            bill=l.train(r,rows,lr=lr)
            put(path/'bill.json',bill)
        l.checkbill(bill,rows)
        assert bill['lr']==lr
    if check:assert ds==prev['training']
    else:state['after']=adapter_digest(r)
    assert (state['before']==state['after'])==(not rows)
    metrics={}
    for name,keys,support in targets:
        metrics[name]=deploy(path,name,keys,support,r,tk)
        if not check:assert adapter_digest(r)==state['after']
    assert pins(m,ref)==lock
    rec=dict(job=job,args=args,pins=lock,training=ds,state=state,metrics=metrics,device=meta['device'],
             digests={k:sha(path/k)for k in files})
    print(args,metrics,flush=True)
    if check:
        assert prev==rec and job!=os.environ['SLURM_JOB_ID']
        put(path/'checked.json',dict(rec,verifier=os.environ['SLURM_JOB_ID'],receipt=sha(path/'complete.json')))
    else:put(path/'complete.json',rec)
if __name__=='__main__':
    op=sys.argv[1];assert op in ('run','check')
    run(sys.argv[3:]if op=='check'else sys.argv[2:],sys.argv[2]if op=='check'else os.environ['SLURM_JOB_ID'],op=='check')
