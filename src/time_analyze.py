"""Reconstruct paired clocks from receipts after matching against the census."""
import math,sys
import time_rules as tr
from release import *
import stats_io as io
import release_report as rr


def control(sid,b,phase,ids,chosen):
    """The warm and measured checkpoint grades must agree with fixed tables."""
    bits=chosen[f'errors_{sid}']
    preds=chosen[f'pred_{sid}']
    return bits[phase,ids],preds[phase,ids]


def receive(sid,b,signature,cases,arrays,records,detail,warm,partial=False):
    tag=tr.name(sid,b)
    files=list(io.RUNS.glob(tag+'_*/done.json'))
    if partial and not files:
        files=list(io.RUNS.glob(tag+'_*/args.json'))
        if not files:return
        path=files[-1].parent
        meta=dict(device=load(path/'environment.json')['gpu']) if (path/'environment.json').exists() else {}
        if not (path/'warm.npz').exists():return
    else:
        if len(files)!=1:raise ValueError((tag,files))
        path=files[0].parent
        meta=load(path/'done.json')
        for key,f in [('env','environment.json'),('source','hashes.json'),('config','args.json'),('warm','warm.npz')]:
            assert meta[key]==digest(path/f)
        assert meta['commit']==digest(COMMIT) and meta['signature']==signature
        assert tuple(meta['methods'])==tr.sequence(sid,b)
        assert set(meta['measured'])==set(meta['methods'])
    assert load(path/'args.json')==dict(sid=sid,branch=b,signature=signature)
    assert tr.family(sid,b) in meta['device'].lower()
    for name,sha in load(path/'hashes.json').items():
        assert sha==digest(path/'code'/name)
    rec=cases[2*sid+b]
    keys=dict(**identifiers(sid),branch=b,update=SNAPS[b],device=tr.family(sid,b),job=path.name)
    d=taskdata(keys['task'])
    wc=restore(path/'warm.npz')
    for slot in [b,2,3]:
        y,t=control(sid,b,slot,np.arange(128),arrays)
        got=wc[f's{slot}']
        assert got.shape==(128,)
        warm.append(dict(**keys,slot=slot,calls=128,changed=int((got!=t).sum()),
                 grades=int(((got!=d['key'][:128])!=y).sum())))
    billed=real=0
    for position,method in enumerate(tr.sequence(sid,b)):
        file=path/(method+'.json')
        if partial and not file.exists():break
        log=load(file)
        if not partial:assert digest(file)==meta['measured'][method]
        out=restore(path/(method+'.npz'),log['sha'])
        index=0
        seen=np.zeros((4,N),bool)
        stages=[]
        target=dict(**keys,method=method,position=position)
        def ask(wave,phase,slots,ids):
            nonlocal index
            values=[]
            for k in slots:
                p='b'+str(index)
                ans=log['records'][index];index+=1
                assert (ans['feature'],ans['wave'],ans['phase'],ans['slot'])==(p,wave,phase,k)
                loc=out[p+'_ix']
                assert np.array_equal(loc,ids) and (loc>=0).all() and (loc<N).all()
                assert len(loc)==len(np.unique(loc))==ans['n']
                assert not seen[k,loc].any()
                seen[k,loc]=True
                assert ans['slots']==BLOCK*((len(loc)+BLOCK-1)//BLOCK)
                assert ans['padded']==WIDTH*ans['slots'] and ans['tokens']==d['length'][loc].sum()
                pred=out[p+'_pred'];grade=out[p+'_grade']
                assert np.array_equal(grade,pred!=d['key'][loc])
                old,choice=control(sid,b,k,loc,arrays)
                point=dict(**target,**ans,changed=int((pred!=choice).sum()),grades=int((grade!=old).sum()))
                stages.append(point);detail.append(point)
                values.append(grade)
            return np.asarray(values)
        new=tr.run(sid,b,method,ask)
        assert index==len(log['records']) and new==log['ans']
        assert new['cost']==int(seen.sum())<=N
        assert np.array_equal(seen[2],seen[3])
        assert [v['slot'] for v in log['transition']]==[b,2,3]
        total={k:sum(v[k] for v in stages) for k in ('n','tokens','padded','slots','seconds','ties','changed','grades')}
        assert total['n']==new['cost']
        billed+=total['padded'];real+=total['tokens']
        clocks=sum(v['elapsed'] for v in log['transition'])
        q=dict(**target,rounds=new['rounds'],wall=log['wall'],switch=clocks,
               other=log['wall']-clocks-total['seconds'],
               Y=int(seen[b].sum()),old=int(seen[3].sum()),**total,
               occupancy=total['n']/total['slots'],tokens_share=total['tokens']/total['padded'],
               init=meta.get('setup'),trial_s=meta.get('elapsed'),
               before=log['before']['reading'],after=log['after']['reading'])
        assert q['other']>=-1e-5
        for i,estimate in enumerate(new['estimate'],1):
            truth=float(rec['T'+str(i)])/N
            q['estimate'+str(i)]=estimate;q['truth'+str(i)]=truth
            q['error'+str(i)]=100*(estimate-truth)
        records.append(q)
        print(sid,b,method,round(q['wall'],3),q['rounds'],q['n'],q['grades'])
    if not partial:
        assert meta['total']['eval']==meta['warm_counts']['eval']+real
        assert meta['total']['eval_padded']==meta['warm_counts']['eval_padded']+billed


def paired(records):
    comparisons=[]
    for (s,b),group in io.group(records,['sid','branch']).items():
        d={v['method']:v for v in group}
        assert len(group)==len(d)==4
        A=d['insertion'];Q=d['quota'];U=d['uniform'];O=d['original']
        delta=A['wall']-Q['wall']
        waves=Q['rounds']-A['rounds']
        comp=dict(**identifiers(s),branch=b,update=SNAPS[b],device=A['device'],job=A['job'],
                  saved=waves,slower_s=delta,cutoff=delta/waves if waves>0 else '',
                  ratio=A['wall']/Q['wall'],ratio_uniform=A['wall']/U['wall'],
                  ratio_original=A['wall']/O['wall'],slots=A['slots']/Q['slots'],
                  infer=A['seconds']/Q['seconds'],t91=A['wall'],t88=O['wall'],quota=Q['wall'],uniform=U['wall'],
                  quota_rounds=Q['rounds'])
        for L in (0,.1,1,10,60):
            comp['latency_'+str(L)]=(A['wall']+A['rounds']*L)/(Q['wall']+Q['rounds']*L)
        comparisons.append(comp)
    assert len(comparisons)==16
    rr.write('timing_pairs',comparisons)
    summary=[]
    for kind in ('all','model','device','update','dataset'):
        split={('all',):comparisons} if kind=='all' else io.group(comparisons,[kind])
        for (group,),rows in split.items():
            fields=['saved','slower_s','ratio','ratio_uniform','ratio_original','slots','infer','t91','t88','quota','uniform',
                   'quota_rounds','latency_0.1','latency_1','latency_10','latency_60']
            row=dict(group=group,trials=len(rows),**{f:np.median([v[f] for v in rows]) for f in fields},
                   min_ratio=min(v['ratio'] for v in rows),max_ratio=max(v['ratio'] for v in rows),
                   speed_wins=sum(v['ratio']<1 for v in rows),round_wins=sum(v['saved']>0 for v in rows))
            summary.append(row)
            print(row)
    rr.write('timing_summary',summary)
    main=summary[0]
    print('Prediction on time',main['ratio']>.95,'prediction on waves',main['saved']>5)
    return summary


def run(partial=False):
    signature=tr.validate_code()
    cases,arrays=rr.observed(True)
    rows=[];detail=[];warm=[]
    for sid in range(8):
        for b in (0,1):receive(sid,b,signature,cases,arrays,rows,detail,warm,partial)
    print('graded',sum(v['n'] for v in rows),'changes',sum(v['changed'] for v in rows),
          'flips',sum(v['grades'] for v in rows),'warm',sum(v['grades'] for v in warm))
    if partial:return
    assert len(rows)==64
    for name,values in [('timing',rows),('timing_requests',detail),('timing_warm',warm)]:
        rr.write(name,values)
    paired(rows)
    assert sum(v['grades'] for v in rows+warm)==0,'fixed-grade assumption fails for timing reruns'


if __name__=='__main__':run('--partial' in sys.argv)
