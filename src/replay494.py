"""Rebuild the public programme, tool calls and all committed model decisions before evaluation."""
from clerk494 import ROOT,OUT,DOC,sha,write,read,Path,os,sys,token,locked,intake,checked,digest,Counter,Local,customer_context,agent_context,propose,participants,letters,params,name,files
from replay493 import validate
def dest(job):return OUT/job
def pins():return {p.name:sha(p)for p in files()+[Path(__file__)]}
def find(job):
    [x]=(ROOT/'runs').glob('clerk494_*_'+job+'/complete.json');d=x.parent;r=read(x)
    z=read(d/'args.json');a=params(z['model'],z['opening'])
    assert z==vars(a)and d.name==name(a)+'_'+job and r['job']==job
    assert r['inputs']==sha(DOC)and r['intake']==sha(intake(a.opening)/'seal.json') and r['output']==sha(d/'events.json')
    stamp=read(d/'hashes.json')
    assert stamp=={p.name:sha(p)for p in files()}and all(sha(d/'code'/k)==v for k,v in stamp.items())
    return d,a,r
def case(prefix,transcript,agent,customer,role):
    run=Local(prefix);g=propose(prefix);msg=None;tags=letters(agent)
    for line in transcript['events']:
        q=g.send(msg)
        assert q==line['q']
        t=q['type']
        if t in ('read','write'):
            msg=run.do(q)
            assert line==dict(q=q,value=msg)
        else:
            e=line['e']
            assert line==dict(q=q,e=e)
            if t=='choice':
                x,_=agent_context(agent,q)
                assert e['fp']==digest(x)and e['inp']==len(x)
                assert e['tokens']==tags[:len(q['options'])]
            elif t=='address':
                x,c=agent_context(agent,q);validate(agent,x,c,e,'agent')
            else:
                x,c=customer_context(customer,q,prefix,role);validate(customer,x,c,e,'user')
            msg=run.reply(q,e)
    try:g.send(msg)
    except StopIteration as end:
        record=run.finish(end.value)
        assert dict(events=transcript['events'],**record)==transcript
        return record['bill']
    raise AssertionError('truncated events')
def seal(job):
    checked();d,a,r=find(job);signals=read(d/'events.json')
    _,c,base=locked(a.opening);missions=participants();agent=token(a.model);customer=token(c.model)
    assert list(signals)==list(base)==list(missions) and digest(list(signals))==r['roster']
    bill=Counter()
    for k,v in signals.items():bill.update(case(base[k],v,agent,customer,missions[k]))
    assert dict(bill)==r['used']
    print('verified',write(dest(job)/'seal.json',dict(job=job,run=d.name,receipt=sha(d/'complete.json'),
             source=pins(),charges=dict(bill))))
def records(job):
    d,a,r=find(job);p=read(dest(job)/'seal.json')
    assert p['source']==pins()and p['receipt']==sha(d/'complete.json')and p['job']==job and p['run']==d.name
    return p,a,read(d/'events.json')
if __name__=='__main__':
    os.umask(0o077);seal(sys.argv[1])
