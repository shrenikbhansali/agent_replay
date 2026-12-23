"""Same purchase under three levels of information. Commit to one listing, then run checkout separately."""
import sqlite3,sys,os,random,json,time
import shop1156 as sh
from trace499 import hx,sha,put,ROOT,Path
import numpy as np
OUT=ROOT/'results/program/1159'
JOBS={'bank':'7902007','development':'7902011','probe':'7902009'}
VIEWS=('direct','members','inspect')
def read(p):return json.loads(p.read_text())
def path(group):return sh.OUT/group/JOBS[group]
def records(group):
    p=path(group)
    ref=read(p/'checked.json')
    assert ref['pins']==sh.pins() and ref['digest']==sha(p/'traces.jsonl')
    rows=[json.loads(line)for line in(p/'traces.jsonl').read_text().splitlines()]
    assert sh.metrics(rows)==ref['stats'] and [r['id']for r in rows]==list(sh.split(group))
    return rows
def pins(m):
    files=[Path(__file__).resolve(),ROOT/'notes/1159_pre.md',ROOT/'env'/(m+'.json'),ROOT/'src/cxlearn938.py',ROOT/'src/cx937.py',
           *[path(k)/'checked.json'for k in JOBS]]
    return {str(p.relative_to(ROOT)):sha(p)for p in files}
def prompt(q,items,previews,view):
    assert len(items)==10 and view in VIEWS
    specs={x['key']:x['options']for x in previews}if view!='direct'else{}
    rows=[]
    for i,x in enumerate(items):
        assert x['rank']==i
        body=f"{i}. "+x['title'][:210]+' '+x['price'][:50]
        if x['key']in specs:
            body+=' [inspected]'
            if view=='inspect':
                groups=specs[x['key']]
                details=' / '.join(g['name']+': '+', '.join(g['values'])for g in groups)
                body+=' '+(details[:340]or 'No listed options.')
        rows.append(body)
    return [dict(role='system',content='Shop for the requested product. Reply only with the single digit identifying the best listing.'),
        dict(role='user',content=q+'\nSearch results:\n'+'\n'.join(rows)+'\nListing number:')]
def msg(x,v):return prompt(x['goal'],x['items'],x['previews'],v)
def training(tk,arm,seed):
    import cxlearn938 as l
    rows=[x for k in ('bank','development')for x in records(k)if x['same']]
    assert len(rows)==len(set(x['id']for x in rows))==324
    assert all(x['reward']==x['short_reward']==1 and x['back'] for x in rows)
    random.Random(seed).shuffle(rows)
    steps=[];labels=[]
    for j in range(0,len(rows),6):
        step=[]
        for x in rows[j:j+6]:
            label=[sh.w.click(c['key'])for c in x['items']].index(x['target'])
            labels.append((x['id'],x['target'],label))
            for v in VIEWS:step.append((x['id']+'_'+v,msg(x,v),str(label),float(v==arm)))
        steps.append(step)
    enc=l.tokenize(tk,steps)
    assert all(len(y)==2 for step in enc for k,p,y,w in step)
    return enc,dict(labels=hx(labels),prompts=hx([[z[:-1]for z in step]for step in enc]),stats=l.summarize(enc))
def inputs(tk):
    import cxlearn938 as l
    probe=records('probe')
    xs=l.inputs(tk,[msg(x,v)for x in probe for v in VIEWS])
    digits=[l.c.encode(tk,str(i))for i in range(10)]
    assert len(set(map(tuple,digits)))==10 and all(len(y)==1 for y in digits)
    assert len(xs)==1152 and max(map(len,xs))<4096
    for i in range(10):
        p=msg(probe[i],VIEWS[0])
        assert l.c.encode(tk,l.chat(tk,p)+str(i))==xs[3*i]+digits[i]
    return xs,[y[0]for y in digits]
def scores(r,xs,digits):
    import torch,cxlearn938 as l
    order=sorted(range(len(xs)),key=lambda i:len(xs[i]))
    values=np.full((len(xs),len(digits)),np.nan)
    r.net.eval()
    with torch.inference_mode():
        while order:
            b=min(len(order),48)
            while b>1 and len(xs[order[b-1]])*b>24576:b-=1
            group=order[:b];order=order[b:]
            w=len(xs[group[-1]])
            ids=torch.tensor([[r.tok.pad_token_id]*(w-len(xs[i]))+xs[i]for i in group],device='cuda')
            mask=torch.tensor([[0]*(w-len(xs[i]))+[1]*len(xs[i])for i in group],device='cuda')
            pos=mask.cumsum(1).masked_fill(mask==0,1)-1
            hidden=r.decoder(input_ids=ids,position_ids=pos,attention_mask=mask,use_cache=False).last_hidden_state
            values[group]=l.readout(r,hidden[:,-1])[:,digits].float().cpu().numpy()
    assert np.isfinite(values).all()
    return values.reshape(384,len(VIEWS),10)
def main(job,args,check):
    import cxlearn938 as l
    m,seed,arm=args;seed=int(seed)
    assert m in ('o37','gr8','phi14','ms24') and arm in VIEWS
    p=OUT/job;files=['environment.json','scores.json','bill.json','adapter.safetensors']
    if check:
        ref=read(p/'complete.json')
        assert ref['args']==args and ref['pins']==pins(m)
        assert all(sha(p/f)==ref['files'][f]for f in files)
        tk=l.c.get_tokenizer(m)
    else:
        p.mkdir(parents=True)
        l.MODELS=tuple(set(l.MODELS+('phi14','ms24')))
        r=l.init(m,seed,p);tk=r.tok
        if m in ('ms24','phi14'):r.budget=2400
    enc,ds=training(tk,arm,seed)
    xs,digits=inputs(tk)
    print('training',ds,'max',max(map(len,xs)))
    if check:
        vals=read(p/'scores.json');bill=read(p/'bill.json')
    else:
        from peft import get_peft_model_state_dict
        from safetensors.torch import save_file
        vals=dict(base=scores(r,xs,digits).tolist())
        bill=l.train(r,enc);put(p/'bill.json',bill)
        save_file({k:v.detach().cpu().contiguous()for k,v in get_peft_model_state_dict(r.net).items()},str(p/'adapter.safetensors'))
        vals['student']=scores(r,xs,digits).tolist();put(p/'scores.json',vals)
    l.checkbill(bill,enc)
    assert set(vals)=={'base','student'}
    assert all(np.shape(v)==(384,3,10)and np.isfinite(v).all()for v in vals.values())
    picks={k:np.argmax(v,axis=2).tolist()for k,v in vals.items()}
    receipt=dict(args=args,job=job,training=ds,eval_inputs=hx([xs,digits]),picks=picks,files={f:sha(p/f)for f in files},pins=pins(m))
    if check:
        assert receipt==ref
        put(p/'checked.json',dict(receipt,verifier=os.environ['SLURM_JOB_ID']))
    else:put(p/'complete.json',receipt)
    print('done',job,args,ds)
if __name__=='__main__':
    if sys.argv[1]=='check':main(sys.argv[2],sys.argv[3:],True)
    else:main(os.environ['SLURM_JOB_ID'],sys.argv[2:],False)
