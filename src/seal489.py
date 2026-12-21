"""Replay a completed retail transcript using the pinned scripts and observations, before grading."""
from duo489 import ROOT,OUT,DOC,READY,read,write,sha,params,files,name,token,participants,digest,os,sys,Path
from retail488 import reset,state,tools,invoke,END,checked
from surface489 import agent,user,clean,parse,request,STOP,CAP
from collections import Counter
def sources():
    return {p.name:sha(p)for p in files()+[Path(__file__)]}
def dest(job):return OUT/job
def find(job):
    [p]=(ROOT/'runs').glob('store489_*_'+job+'/complete.json')
    d=p.parent;r=read(p);t=read(d/'args.json')
    a=params(t['model'])
    assert t==vars(a)and d.name==name(a)+'_'+job and r['job']==job
    assert r['inputs']==sha(DOC)and r['sim']==sha(READY)and r['output']==sha(d/'turns.json')
    pin=read(d/'hashes.json')
    assert pin=={p.name:sha(p)for p in files()}and all(sha(d/'code'/k)==v for k,v in pin.items())
    return d,a,r
def verify_case(rec,mission,tr,limit,total):
    db=reset();last='user';public=[];transcript=[];finish=None;counter=0
    for q in rec['turns']:
        assert finish is None and q['role']==last
        model=tr[last];out=q['ids']
        assert 1<=len(out)<=CAP[last]and out.count(model.eos_token_id)==int(q['eos'])
        if q['eos']:assert out[-1]==model.eos_token_id
        else:assert len(out)==CAP[last]
        assert model.decode(out[:-1]if q['eos']else out,skip_special_tokens=False,clean_up_tokenization_spaces=False)==q['text']
        if last=='agent':x,k=request(model,last,agent(),transcript)
        else:x,k=request(model,last,user(mission),public)
        assert q['inp']==len(x)and k==q['context']and len(x)<=q['batch_input']<=4096-CAP[last]
        assert len(out)<=q['batch_output']<=CAP[last]
        total[last+'_actions']+=1;total[last+'_input']+=len(x);total[last+'_output']+=len(out)
        msg=clean(q['text'],last)
        if last=='user':
            if STOP in msg:finish='customer_stop'
            else:
                turn=['customer',msg];transcript.append(turn);public.append(turn);last='agent'
            continue
        counter+=1;call,kind=parse(msg)
        assert counter<=limit and q['call']==call and q['format']==kind
        if call['name']=='respond':
            turn=['agent',call['arguments']['content']];transcript.append(turn);public.append(turn)
            last='user';assert 'result'not in q
        else:
            value=invoke(db,call['name'],call['arguments'])
            assert value==q['result']
            transcript.append(['tool',call,value]);last='agent'
            if call['name']==END:finish='transfer'
        if counter==limit and finish is None:finish='limit'
    assert finish and finish==rec['exit']and state(db)==rec['final']
    return counter
def seal(job):
    checked();d,a,r=find(job)
    turns=read(d/'turns.json');missions=participants()
    assert list(missions)==list(turns)and r['roster']==digest(list(missions))
    tr=dict(agent=token(a.model),user=token(a.customer))
    used=Counter();totals=[]
    for u,events in turns.items():
        totals.append(verify_case(events,missions[u],tr,a.limit,used))
    assert dict(used)==r['used'] and len(turns)==28
    print('replayed',sum(totals),'agent actions across',len(turns),'cases')
    print('receipt',write(dest(job)/'seal.json',dict(source=sources(),run=d.name,receipt=sha(d/'complete.json'),job=job,charges=dict(used))))
def locked(job):
    pin=read(dest(job)/'seal.json')
    assert pin['source']==sources()and pin['job']==job
    d,a,r=find(job)
    assert pin['receipt']==sha(d/'complete.json')and pin['run']==d.name
    return pin,a,read(d/'turns.json')
if __name__=='__main__':
    os.umask(0o077);seal(sys.argv[1])
