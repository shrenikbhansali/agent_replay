"""A state-independent grammar, with no menu in any student prompt."""
import sqlite3,sys,os
from pathlib import Path
import credit1175 as c
from credit1175 import ROOT,sha,h,s,st,u,load,put,l,hx
OUT=ROOT/'results/program/1184'
PLAN=ROOT/'notes/1184_pre.md'
SYSTEM=('Play ALFWorld. Complete the household task. Use the observations to track what you have seen and carried. '
        'Search unexplored places if needed. Respond with exactly one command, with no explanation. '
        'Commands include go to PLACE, open PLACE, close PLACE, take OBJECT from PLACE, move OBJECT to PLACE, '
        'heat OBJECT with PLACE, cool OBJECT with PLACE, clean OBJECT with PLACE, use OBJECT, look and inventory. '
        'Replace PLACE and OBJECT with the exact name and number from the room, for example go to desk 1.')
def render(intro,hist,menu,support,keep=50):
    body=intro.strip()+'\n'
    if hist:body+='\n'.join('> '+cmd+'\n'+obs.strip()for cmd,obs in hist[-keep:])+'\n'
    if support=='cue':body+='Memory suggestion: '+s.cue(intro,hist)+'\n'
    body+='Task: '+h.mission(intro)+'\nNext command:'
    return [dict(role='system',content=SYSTEM),dict(role='user',content=body)]
def pins(m):
    files=[Path(__file__),PLAN,Path(c.__file__),Path(c.p.__file__),Path(u.__file__),Path(st.__file__),st.LOCK]
    return dict(s.pins(m,'memory'),**{str(f.relative_to(ROOT)):sha(f)for f in files})
def setup():
    s.render=render
def preflight():
    setup();n=0
    for v in c.p.examples('memory'):
        intro,hist,menu=v['inputs']
        for support in ('none','cue'):
            y=render(intro,hist,menu,support)
            assert y==render(intro,hist,['sentinel'],support)==render(intro,hist,None,support)
            assert 'Available commands:'not in y[1]['content']
        n+=1
    assert n==1776
    print(n,'menu invariance checks')
def practice(tk,arm,seed):
    if arm=='base':return [],None
    return c.dataset(tk,seed,'memory','memory',arm)
def run(args,job,check):
    m,seed,arm,block=args;seed=int(seed)
    assert arm in ('never','always','mix','base')and block in ('probe','stream','both')
    c.configure(m);setup()
    cl=pins(m);path=OUT/job
    if check:
        prev=load(path/'complete.json')
        assert prev['args']==args and prev['job']==job and prev['pins']==cl
        assert all(sha(path/k)==v for k,v in prev['digests'].items())
        state=prev['state'];r=None;tk=l.c.get_tokenizer(m)
    else:
        path.mkdir(parents=True);r=l.init(m,seed,path);tk=r.tok
        if m in ('phi14','ms24'):r.budget=2304
        state=dict(before=u.adapter_digest(r))
    meta=load(path/'environment.json')
    assert meta['model']==m and meta['seed']==seed and meta['base']==load(ROOT/'env'/(m+'.json'))
    xs,ds=practice(tk,arm,seed)
    files=['environment.json'];metrics={}
    if xs:
        files.append('bill.json')
        if check:bill=load(path/'bill.json')
        else:
            print('fit',m,arm,ds,flush=True);bill=l.train(r,xs);put(path/'bill.json',bill)
        l.checkbill(bill,xs)
        assert bill['lr']==.0001 and ds['stats']['n']==1776
    if check:assert ds==prev['training']
    else:state['after']=u.adapter_digest(r)
    assert (state['before']==state['after'])==(arm=='base')
    for name in ('probe','stream')if block=='both'else (block,):
        if name=='probe':keys=h.panels()['probe']
        else:
            keys,allocation=st.design();assert load(st.LOCK)==allocation
        for view in ('none','cue'):
            label=name+'_'+view
            metrics[label]=u.deploy(path,label,keys,view,r,tk)
            files.append(label+'.jsonl')
            if not check:assert u.adapter_digest(r)==state['after']
    assert pins(m)==cl
    rec=dict(args=args,job=job,device=meta['device'],training=ds,state=state,pins=cl,
             digests={f:sha(path/f)for f in files},metrics=metrics)
    if check:
        assert rec==prev and os.environ['SLURM_JOB_ID']!=job
        put(path/'checked.json',dict(rec,verifier=os.environ['SLURM_JOB_ID'],receipt=sha(path/'complete.json')))
    else:put(path/'complete.json',rec)
if __name__=='__main__':
    mode=sys.argv[1];assert mode in ('run','check','preflight')
    if mode=='preflight':preflight()
    elif mode=='check':run(sys.argv[3:],sys.argv[2],True)
    else:run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
