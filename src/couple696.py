"""Re-pair identical streams of past decisions and legal menus, one batch at a time."""
import sqlite3,sys,os,collections,functools,time,itertools,math
import held665 as held
from held665 import ROOT,Path,hx,put,sha,load,fit,choose,gen,panel,t,lib,data,cold,CAP
OUT=ROOT/'results/program/696'
DOC=ROOT/'notes/696_pre.md'
CELLS='BEHRFNA'
COPIES=[4,3,2,2,1,1]
SEED=10696
def config(m,order,cell):
    a=fit.config(m,order,'VM')
    assert cell in list(CELLS)
    a.cell=cell
    a.step_sizes=[v*(i+1)for i,v in enumerate(COPIES)]
    del a.batch
    return a
def pins(a):
    sig=held.pins(a)
    for k in [Path(__file__),Path(held.__file__),DOC]:
        sig['files'][str(k.resolve().relative_to(ROOT))]=sha(k)
    return sig
def folder(a,j):return ROOT/'runs'/('_'.join(['couple696',a.m,a.order,a.cell,j]))
def dest(a):return OUT/a.m/a.order/a.cell
def names(order,n):
    codes=[]
    for i in range(n):
        [new]=set(fit.state(order,i)[0])-set(codes)
        codes.append(new)
    return codes
def width(n):return n if n<=2 else min(n-1,3)
def menu(codes,j):return [codes[(j+v)%len(codes)]for v in range(width(len(codes)))]
def interface(shown):
    return '\nAvailable routines:\n'+'\n'.join(shown)if shown else ''
def render(item,bank,shown):
    msg=cold.message(item,bank,[])
    assert set(shown)<=set(bank)and len(shown)==len(set(shown))
    text=interface(sorted(bank))
    assert msg.count(text)==1
    return msg.replace(text,interface(shown))
@functools.lru_cache(None)
def permutations(n):
    return [list(z)for z in itertools.permutations(range(n))if all((j-v)%n<width(n)for j,v in enumerate(z))]
def coupling(cell,n,s,c):
    if n<=2:return list(range(n))
    w=width(n)
    if cell=='R':
        opts=permutations(n)
        return opts[int(hx([SEED,'random',n,s,c]),16)%len(opts)]
    if cell=='H':
        offset=sorted(range(w),key=lambda j:hx([SEED,'offset',n,c,s//w,j]))[s%w]
    else:offset=w-1 if cell=='E'else 0
    return [(j-offset)%n for j in range(n)]
def practice(tr,a,i):
    n=i+1;codes=names(a.order,n)
    bank,mem,fresh=fit.state(a.order,i)
    before=fit.state(a.order,i-1)[1]if i else []
    pools=[[z for z in before+fresh if z['at']==j]for j in range(n)]
    assert all(pools)and all(x['call'].split(' | ')[0]==codes[j]for j,b in enumerate(pools)for x in b)
    copies=COPIES[i];slots=18*copies
    second={g['case']:g['second']for k in range(n)for g in fit.released(a.order,k)}
    picked=[fit.select(b,slots,i,'bucket'+str(j))for j,b in enumerate(pools)]
    table={};steps=[];feed=[];menus=[];joint=collections.Counter();keys=[]
    for epoch in range(2):
        drawn=[sorted(range(slots),key=lambda p:hx([SEED,'shuffle',i,epoch,j,p]))for j in range(n)]
        for step in range(18):
            s=18*epoch+step;items=[];views=[]
            for c in range(copies):
                mapping=coupling(a.cell,n,s,c)
                assert sorted(mapping)==list(range(n))
                for target,j in enumerate(mapping):
                    row,b=picked[target][drawn[target][step*copies+c]];k=row['key']
                    x=dict(row,q=second[k])if b else row
                    if a.cell=='A':shown=sorted(codes[:1+target])
                    elif a.cell=='F':shown=sorted(codes)
                    elif a.cell=='N':shown=[]
                    else:shown=sorted(menu(codes,j))
                    assert not shown or codes[target]in shown
                    assert lib.decode(x['call'],bank)
                    key=hx([x,shown])
                    if key not in table:table[key]=(key,render(x,bank,shown),x['call'])
                    joint[tuple(shown),target]+=1
                    items.append((key,hx(x)));views.append(hx(interface(shown)));keys.append(k)
            if a.cell in 'BEHR':
                assert sorted(views)==sorted([hx(interface(sorted(menu(codes,j))))for j in range(n)]*copies)
            assert len(items)==a.step_sizes[i]
            order=sorted(range(len(items)),key=lambda p:hx([SEED,'position',i,s,p]))
            steps.append([items[p][0]for p in order]);feed.append([items[p][1]for p in order])
            menus.append(sorted(views))
    text=cold.encoded(tr,table.values())
    counts=collections.Counter()
    for (shown,j),f in joint.items():counts[shown]+=f
    excess=sum(f*math.log((len(shown)or n)*f/counts[shown])for (shown,j),f in joint.items())/len(keys)
    if a.cell in 'BEHFN':
        expected=math.log(width(n))if a.cell in 'BE'and width(n)<n else 0
        assert abs(excess-expected)<1e-10
    budget=cold.costs(text,steps,dict(slots=n*slots,old=i*slots,examples=len(fresh),unique=len(set(keys)),
          sequence=hx(keys),inventory=hx(bank),memory=hx(mem),code=hx(text),prompts=hx(table),
          feed=hx(feed),menus=hx(menus),excess=excess,names=codes,counts=[len(p)for p in pools],
          pairs=[[list(shown),j,f]for (shown,j),f in sorted(joint.items())]))
    return text,steps,budget
def display(codes,mem,q):
    ranks=data.neighbors(q,mem,len(mem))
    diff=list(dict.fromkeys(z['call'].split(' | ')[0]for z in ranks))
    assert set(diff)==set(codes)
    return dict(full=sorted(codes),reverse=sorted(codes,reverse=True),omit=[],rank=sorted(diff[:3]),
          **{'m'+str(j):sorted(menu(codes,j))for j in range(len(codes))})
def queries(a,i):
    bank,mem,_=fit.state(a.order,i)
    codes=names(a.order,i+1)
    tasks=held.public(a.order,i)[32:]
    if i==5:tasks=tasks+sum([held.public(a.order,j)[32:]for j in range(i)],[])
    assert len({x['case']for x in tasks})==len(tasks)==84+420*(i==5)
    assert not {x['case']for x in tasks}&{z['key']for z in mem}
    msgs={};routes={}
    for x in tasks:
        k=x['case'];item=dict(key=k,q=x['q'],places=data.scene(x['obs']))
        routes[k]={}
        views=display(codes,mem,item['q'])if i==5 else {'full':sorted(bank)}
        for v,shown in views.items():
            msg=render(item,bank,shown)
            code=hx(msg);routes[k][v]=code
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
            msgs,routes,bank=queries(a,i)
            for cell in CELLS:
                sub=config(a.m,a.order,cell)
                rows,batches,fee=practice(tr,sub,i)
                assert all(fee[k]==budget[k]for k in ('slots','old','steps','outputs','feed','inventory','memory','sequence','unique'))
                if cell in 'BEHR':assert fee['menus']==budget['menus']and fee['inputs']==budget['inputs']
                assert all(text[j][2]==rows[k][2]for x,y in zip(steps,batches,strict=True)for j,k in zip(x,y,strict=True))
                print('check',i,cell,len(msgs),fee['inputs'],fee['padded'],fee['excess'],flush=True)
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
