"""Control the pairing of a harmless interface detail with the answer during replay."""
import sqlite3,sys,os,collections,functools,time,itertools
import held665 as held
from held665 import ROOT,Path,hx,put,sha,load,fit,choose,gen,panel,t,lib,data,cold,CAP
OUT=ROOT/'results/program/685'
DOC=ROOT/'notes/685_pre.md'
CELLS=('OD','PD','CD','OR','PR','CR','N')
def config(m,order,cell):
    a=fit.config(m,order,'VM')
    assert cell in CELLS
    a.cell=cell
    return a
def pins(a):
    sig=held.pins(a)
    for k in [Path(__file__),Path(held.__file__),DOC]:
        sig['files'][str(k.resolve().relative_to(ROOT))]=sha(k)
    return sig
def folder(a,j):return ROOT/'runs'/('_'.join(['menu685',a.m,a.order,a.cell,j]))
def dest(a):return OUT/a.m/a.order/a.cell
def interface(bank,style,view):
    names=sorted(bank);header='\nAvailable routines:\n'
    assert (0<=view<len(names))or (style=='N'and view==-1)
    if style=='N':return ''if view<0 else header+'\n'.join(names)
    if style=='D':return '\nLibrary version: '+str(view+1)+header+'\n'.join(names)
    assert style=='R'
    return header+'\n'.join(names[view:]+names[:view])
def render(item,bank,style,view):
    msg=cold.message(item,bank,[])
    text=interface(bank,'N',0)
    assert msg.count(text)==1
    return msg.replace(text,interface(bank,style,view))
def practice(tr,a,i):
    bank,mem,fresh=fit.state(a.order,i)
    chosen,old=fit.allocation(a,i)
    keys=[x['key']for x,j in chosen]
    second={g['case']:g['second']for k in range(i+1)for g in fit.released(a.order,k)}
    table={};steps=[];feed=[];menus=[];same=0
    for epoch in range(2):
        order=sorted(range(len(chosen)),key=lambda j:hx([fit.SEED,'shuffle',i,epoch,j]))
        for offset in range(0,len(order),a.batch):
            slot=order[offset:offset+a.batch]
            ages=[chosen[j][0]['at']for j in slot]
            assert len(ages)==a.batch and max(ages)<=i
            if a.cell=='N':views=[-1]*a.batch
            elif a.cell[0]=='C':views=[i]*a.batch
            elif a.cell[0]=='O':views=ages
            else:
                assert a.cell[0]=='P'
                views=[ages[j]for j in sorted(range(a.batch),key=lambda j:hx([10685,'mix',i,epoch,offset,j]))]
            if a.cell[0]in 'OP':assert sorted(ages)==sorted(views)
            same+=sum(v==u for v,u in zip(views,ages,strict=True))
            group=[];targets=[]
            for j,v in zip(slot,views,strict=True):
                row,b=chosen[j];k=row['key']
                x=dict(row,q=second[k])if b else row
                assert lib.decode(x['call'],bank)
                key=hx([x,a.cell[-1],v])
                if key not in table:table[key]=(key,render(x,bank,a.cell[-1],v),x['call'])
                group.append(key);targets.append(hx(x))
            steps.append(group);feed.append(targets)
            menus.append(sorted(hx(interface(bank,a.cell[-1],u))for u in views))
    text=cold.encoded(tr,table.values())
    budget=cold.costs(text,steps,dict(slots=len(chosen),old=old,examples=len(fresh),unique=len(set(keys)),sequence=hx(keys),
          identity=hx(sorted((x['key'],j)for x,j in chosen)),inventory=hx(bank),memory=hx(mem),code=hx(text),prompts=hx(table),
          feed=hx(feed),menus=hx(menus),same=same))
    return text,steps,budget
def queries(a,i):
    bank,mem,_=fit.state(a.order,i)
    tasks=held.public(a.order,i)[32:]
    if i==5:tasks=tasks+sum([held.public(a.order,j)[32:]for j in range(i)],[])
    assert len({x['case']for x in tasks})==len(tasks)==84+420*(i==5)
    assert not {x['case']for x in tasks}&{z['key']for z in mem}
    msgs={};routes={}
    views=([-1,0]if i==5 else [-1])if a.cell=='N'else (list(range(6))if i==5 else [i])
    for x in tasks:
        k=x['case'];item=dict(key=k,q=x['q'],places=data.scene(x['obs']))
        routes[k]={}
        for v in views:
            msg=render(item,bank,a.cell[-1],v)
            code=hx(msg);routes[k][str(v+1)]=code
            assert msgs.setdefault(code,msg)==msg
    return msgs,routes,bank
def origin(a,j):
    d=folder(a,j);z=load(d/'sealed.json')
    assert z['job']==j and z['pins']==pins(a)and z['config']==vars(a)
    assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')
    env=load(d/'environment.json')
    assert env['seed']==a.seed and env['model']==load(ROOT/'env'/(a.m+'.json'))and env['rank']==a.rank and env['target']=='full'
    assert z['out']==sha(d/'results.json')and z['last']==sha(d/'final.safetensors')
    return d,z
def access(a):
    d=dest(a);p=d/'checked.json';r=load(p)
    logs,z=origin(a,r['job'])
    assert r['digest']==sha(logs/'sealed.json')and sha(d/'calls.json')==r['calls']
    return load(d/'calls.json'),z['bills'],sha(p)
def main(mode,*args):
    assert mode in ('train','verify','check')
    job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    if mode=='verify':j,*args=args
    else:j=job
    a=config(*args);stamp=pins(a)
    if mode=='train':
        import torch
        from schoollm import save,verify
        d=folder(a,j);d.mkdir(parents=True,exist_ok=False);code=panel.snapshot(d,stamp)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok
        r.reset();r.net.eval()
        assert all(torch.equal(x,y)for x,y in zip(r.params,r.initial))
        runs=[]
    elif mode=='verify':
        d,z=origin(a,j);runs=load(d/'results.json');tr=panel.FixedSize(t.tokenizer(a.m))
    else:tr=panel.FixedSize(t.tokenizer(a.m))
    lines=[];bills=[];distinct=0
    for i in range(6):
        text,steps,budget=practice(tr,a,i)
        if mode=='train':
            r.net.eval();test=verify(r,[text[k]for k in steps[0]])
            trace=t.learn(r,text,steps,a)
            r.net.eval()
        elif mode=='check':
            x,y,fee=fit.prepare(tr,a,i)
            assert all(fee[u]==budget[u]for u in ('steps','slots','examples','old','sequence','identity','inventory','memory','outputs'))
            assert all(x[j][2]==text[k][2]for b,c in zip(y,steps,strict=True)for j,k in zip(b,c,strict=True))
            msgs,routes,bank=queries(a,i)
            print('check',i,len(msgs),budget['inputs'],budget['same'],flush=True)
            continue
        else:test=runs[i]['test'];trace=runs[i]['trace']
        assert test<.025
        t.check(a,text,steps,trace)
        for x,y in (('inp','inputs'),('out','outputs'),('padded','padded')):
            assert sum(q[x]for q in trace)==budget[y]
        messages,routes,bank=queries(a,i)
        reader=choose.Decoder(bank)
        if mode=='train':
            outputs={};keys=list(messages)
            for pos in range(0,len(keys),1008):
                outputs.update(reader.greedy(r,{k:messages[k]for k in keys[pos:pos+1008]},cap=CAP,budget=22528))
        else:outputs=runs[i]['outputs']
        assert set(outputs)==set(messages)
        stats=dict(n=len(messages),data=hx(messages),index=hx(routes),inputs=sum(x['tokens']for x in outputs.values()),outputs=sum(len(x['seq'])for x in outputs.values()))
        if mode=='train':runs.append(dict(test=test,trace=trace,budget=budget,read=stats,outputs=outputs))
        else:
            assert runs[i]['read']==stats and runs[i]['budget']==budget
            proposals={}
            for k,msg in messages.items():
                x=outputs[k];reader.check(tr,msg,x,CAP)
                res=gen.decoded(tr,x)
                assert lib.emit(lib.decode(res,bank))==res
                proposals[k]=dict(text=res,inputs=x['tokens'],outputs=len(x['seq']),digest=x['digest'])
            lines.append(dict(routes=routes,proposals=proposals))
        bills.append(dict(train=budget,ask=stats))
        distinct+=len(messages)
        print(mode,a.cell,i,len(bank),len(messages),distinct,round(time.monotonic()-tic,2),flush=True)
    assert stamp==pins(a)
    if mode=='check':tr.check();return
    assert len(runs)==6
    if mode=='train':
        last=save(r,d/'final.safetensors')
        print('sealed',put(d/'sealed.json',dict(job=j,pins=stamp,config=vars(a),code=code,env=sha(d/'environment.json'),
            last=last,out=put(d/'results.json',runs),bills=bills,elapsed=time.monotonic()-tic)))
    else:
        tr.check()
        assert len(lines)==6 and z['bills']==bills
        loc=dest(a)
        print('verified',put(loc/'checked.json',dict(job=j,verifier=job,digest=sha(d/'sealed.json'),calls=put(loc/'calls.json',lines),
            elapsed=time.monotonic()-tic)))
        assert access(a)[0]==lines
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
