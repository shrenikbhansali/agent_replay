"""Paid protocol for four language-routing panels. Replay only signed grades.

To release round r, rebuild each state up to round r from scratch, using no
responses beyond r-1. Stage 5 commits all estimates then reveals a validation
request. Stage 6 independently checks all measurements and computes the census.
"""
from wili import *
import wili_seal
import batches
import stats_io as io
import sys,csv


def fresh():
    return dict(pred=np.full((3,TOTAL),-1,np.int16),logits=np.full((3,TOTAL,len(LETTERS)),np.nan,np.float32))


def check():
    protocol()
    a=load(LAUNCH);b=load(SEAL)
    assert a['controller']==digest(__file__) and a['seal']==digest(SEAL)
    assert b['planner']==digest(ROOT/'src/batches.py') and b['tokens']==digest(BASE/'tokens.json')
    assert b['calibration']==digest(ROOT/'src/wili_seal.py')
    assert b['input']==digest(BASE/'inputs.json') and b['decision']==digest(NOTE)
    for name,h in b['code'].items():assert digest(ROOT/'src'/name)==h
    assert a['calibration']==digest(io.RES/'wili/calibration.csv') and a['timing']==digest(io.RES/'wili/timing.csv')
    assert all(digest(io.RUNS/p/'done.json')==h for p,h in a['receipts'].items())
    return a['prices']


def answer(t,prices,frame,key,wave):
    """Current query on the panel, previous trace and eventual estimate."""
    sl=table(t)
    answers=frame['pred'][:,sl]
    step=batches.requests(N,prices[1:],np.random.default_rng([SEED,3,t]),4)
    spent=0;asked=np.zeros_like(answers,dtype=bool)
    invalid=()
    rec=[]
    try:
        req=next(step)
        for rnd in range(1,5):
            y,x=req.current,req.previous
            for side,q in enumerate((y,x,x)):
                assert len(q)==len(set(q.tolist())) and np.all((q>=0)&(q<N))
                assert not asked[side,q].any()
                asked[side,q]=True
            used=len(y)+sum(prices[1:])*len(x)
            spent+=used
            assert spent<=N and used>0
            rec.append(dict(task=t,dataset=TASKS[t],round=rnd,phase=req.phase,Y=len(y),X=len(x),
                            current=np_key(y+t*N),previous=np_key(x+t*N),cost=used,total=spent))
            if rnd==wave:
                for i,q in enumerate((y,x,x)):assert np.all(answers[i,q]<0)
                return rec,(y+t*N,x+t*N),None
            assert rnd<wave and np.all(answers[0,y]>=0) and np.all(answers[1:,x]>=0)
            sent=(answers[0,y]!=key[sl][y],answers[1:,x]!=key[sl][x])
            req=step.send(sent)
        raise AssertionError('More than four rounds')
    except StopIteration as end:
        r=end.value
        assert isinstance(r,batches.Result) and r.cost==spent and len(rec)==r.rounds<=4
        assert np.array_equal(answers>=0,asked)
        values=dict(task=t,dataset=TASKS[t],rounds=r.rounds,n=r.n,Y=r.current,J=r.previous,cost=spent,left=N-spent,
                    branch=r.branch,t1=float(r.fraction[0]),t2=float(r.fraction[1]))
        for k in ['p','H','r','s','h','c','j','L']:
            values[k]=float(r.info[k]) if k in r.info else None
        return rec,None,values


def append(data,frame,side,part,ids):
    tag=f's{side}_p{part}'
    assert np.all(frame['pred'][side,ids]<0) and len(ids)==len(np.unique(ids))
    data[tag]=ids
    anchors=np.flatnonzero(frame['pred'][side]>=0)[:24]
    data[tag+'_anchor']=anchors
    if len(anchors):
        data[tag+'_pred']=frame['pred'][side,anchors]
        data[tag+'_logits']=frame['logits'][side,anchors]


def query(wave,prices,frame,key):
    choices=[];est=[];trace=[]
    for t in range(len(TASKS)):
        previous,requests,value=answer(t,prices,frame,key,wave)
        trace+=previous
        if value is not None:est.append(value)
        else:choices.append(requests)
    data={}
    if wave<=4:
        y=np.concatenate([v[0] for v in choices]) if choices else np.empty(0,int)
        x=np.concatenate([v[1] for v in choices]) if choices else np.empty(0,int)
        for side,v in enumerate((y,x,x)):append(data,frame,side,0,v)
    else:
        assert len(est)==len(TASKS) and not choices and wave==5
        for side in range(3):
            for t in range(len(TASKS)):
                ids=np.flatnonzero(frame['pred'][side,table(t)]<0)+N*t
                append(data,frame,side,t,ids)
    sizes={k:len(v) for k,v in data.items() if k.count('_')==1}
    return data,dict(trace=trace,est=est,count=sizes,prices=prices,launch=digest(LAUNCH),seal=digest(SEAL),wave=wave)


def issue(wave,obj,data):
    with prefix(wave).with_suffix('.npz').open('xb') as f:np.savez(f,**data)
    obj['file']=digest(prefix(wave).with_suffix('.npz'))
    if wave==5:
        assert len(obj['est'])==len(TASKS)
        f=BASE/'estimates.csv'
        with f.open('x',newline='') as g:
            write=csv.DictWriter(g,fieldnames=list(obj['est'][0]))
            write.writeheader();write.writerows(obj['est'])
        io.write('wili/physical.csv',obj['est'])
        io.write('wili/waves.csv',obj['trace'])
        obj['estimates']=digest(f)
        for row in obj['est']:print('committing',row)
    print('issued',wave,obj['count'],stamp(ref(wave),obj))


def confirm(wave,obj,data):
    sealed=load(ref(wave))
    assert all(v==sealed[k] for k,v in obj.items())
    z=restore(prefix(wave).with_suffix('.npz'),sealed['file'])
    assert z.keys()==data.keys()
    for k,v in z.items():np.testing.assert_array_equal(v,data[k])
    if wave==5:assert sealed['estimates']==digest(BASE/'estimates.csv')


def collect(wave,frame,token,prices,data,plan,receipts,compute):
    for tag,n in plan['count'].items():
        if not n:continue
        side,part=(int(u[1:]) for u in tag.split('_'))
        root,info=wili_seal.received(wave,side,part,receipts)
        output=restore(root/'measured.npz')
        detail,=info['records'];ix=output['idx'];p=output['pred'];scores=output['logits']
        assert np.array_equal(ix,data[tag]) and n==len(ix)==detail['n']
        assert detail['side']==side and detail['model']==MODELS[side]
        assert np.all(frame['pred'][side,ix]<0)
        assert scores.shape==(n,len(LETTERS)) and np.isfinite(scores).all()
        mask=np.arange(len(LETTERS))[None,:]<token['choices'][ix,None]
        valid=np.where(mask,scores,-np.inf)
        ties=int(np.sum(np.sum(valid==valid.max(1,keepdims=True),axis=1)>1))
        assert np.array_equal(p,valid.argmax(1)) and detail['ties']==ties
        assert detail['tokens']==token['length'][ix].sum() and detail['slots']==((n+BLOCK-1)//BLOCK)*BLOCK
        assert detail['padded']==WIDTH*detail['slots']
        frame['pred'][side,ix]=p;frame['logits'][side,ix]=scores
        ctrl=detail['controls']
        assert len(ctrl)==1+int(len(data[tag+'_anchor'])>0)
        for test in ctrl:
            name=test['source'];ids=output[name+'_ix']
            wanted=ix[:BLOCK][::-1] if name=='repeat' else data[tag+'_anchor']
            assert len(ids)==test['n'] and np.array_equal(ids,wanted)
            assert test['changes']==int(np.sum(frame['pred'][side,ids]!=output[name+'_pred']))
            assert test['maxdiff']==float(np.max(abs(frame['logits'][side,ids]-output[name+'_logits'])))
            if test['changes'] or test['maxdiff']:print('control deviation',wave,side,part,test)
            assert test['changes']==0
        compute.append(dict(wave=wave,worker=root.name,part=part,device=info['device'],wall=info['wall'],price=prices[side],
                       control_n=sum(c['n'] for c in ctrl),control_slots=sum(c['slots'] for c in ctrl),
                       control_padded=sum(c['padded'] for c in ctrl),control_seconds=sum(c['seconds'] for c in ctrl),
                       maxdiff=max(c['maxdiff'] for c in ctrl),changes=sum(c['changes'] for c in ctrl),
                       **{k:v for k,v in detail.items() if k!='controls'}))


def run(target):
    assert 1<=target<=6
    prices=check()
    _,token=data();frame=fresh();receipts={};compute=[]
    refs=restore(BASE/'keys.npz',load(BASE/'inputs.json')['keys'])
    key=refs['y']
    assert np.all((key>=0)&(key<token['choices'][:TOTAL]))
    for wave in range(1,min(5,target)+1):
        asks,obj=query(wave,prices,frame,key)
        obj['receipts']=receipts.copy()
        if wave==5:
            assert sum(v['n']*v['price'] for v in compute)==sum(v['cost'] for v in obj['est'])
            assert sum(v['n'] for v in compute)==int((frame['pred']>=0).sum())
        if wave==target:return issue(wave,obj,asks)
        confirm(wave,obj,asks)
        collect(wave,frame,token,prices,asks,obj,receipts,compute)
    assert target==6
    assert np.all(frame['pred']>=0) and sum(z['n'] for z in compute)==TOTAL*3
    bits=(frame['pred']!=key).astype(np.int8)
    cases=[]
    for t,r in enumerate(obj['est']):
        y,u,v=bits[:,table(t)]
        count=np.bincount(y+4*u+2*v,minlength=8)
        row=dict(**r,**{f'n{i:03b}':int(d) for i,d in enumerate(count)},m=int(y.sum()),m1=int(u.sum()),m2=int(v.sum()))
        for i,x in enumerate((u,v),1):
            good=int(((y==1)&(x==0)).sum());back=int(((y==0)&(x==1)).sum())
            row['T'+str(i)]=good;row['U'+str(i)]=back
            row['error'+str(i)]=r['t'+str(i)]-good/N
            assert good-back==int(y.sum()-x.sum())
        print('observed',row['dataset'],row['m']/N,*[row[k]/N for k in ('T1','T2')])
        cases.append(row)
    io.write('wili/cases.csv',cases);io.write('wili/compute.csv',compute)
    file=BASE/'full.npz'
    with file.open('xb') as f:np.savez(f,**frame,bits=bits)
    print('verified',stamp(BASE/'valid.json',dict(prices=prices,commit=digest(ref(5)),file=digest(file),
            receipts=receipts,cases=digest(io.RES/'wili/cases.csv'),compute=digest(io.RES/'wili/compute.csv'))))


if __name__=='__main__':run(int(sys.argv[1]))
