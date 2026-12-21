"""Calibration phase. Set tariffs from timing before acquiring any test response."""
from wili import *
import stats_io as io
import sys


def seal():
    protocol()
    tokens,inputs=data()
    meta=load(BASE/'inputs.json')
    assert meta['plan']==digest(NOTE) and meta['archive']==digest(ARCHIVE)
    assert meta['code']==digest(ROOT/'src/wili_prepare.py') and tokens['code']==digest(ROOT/'src/wili_tokens.py')
    assert meta['settings']==tokens['settings']==digest(ROOT/'src/wili.py')
    assert meta['inputs']==digest(BASE/'inputs.jsonl.gz') and meta['keys']==digest(BASE/'keys.npz')
    assert set(ASSETS)==set(tokens['files'])
    for model in MODELS:
        manifest=load(ROOT/'env'/(model+'.json'))
        assert manifest['model_type']=='olmo2'
        for name,h in tokens['files'].items():assert h==manifest['files'][name]['sha256']
    info=dict(decision=digest(NOTE),tokens=digest(BASE/'tokens.json'),input=digest(BASE/'inputs.json'),
         code={f:digest(ROOT/'src'/f) for f in CODE},planner=digest(ROOT/'src/batches.py'),calibration=digest(__file__),
         models={m:digest(ROOT/'env'/(m+'.json')) for m in MODELS},cal_n=CAL,repeats=4)
    print(stamp(SEAL,info))


def received(t,side,j,receipts):
    root,=[p.parent for p in io.RUNS.glob(worker(t,side,j)+'_*/done.json')]
    info=load(root/'done.json')
    assert info['signature']==digest(ref(t))
    assert load(root/'args.json')==dict(wave=t,side=side,part=j,signature=info['signature'])
    for name,h in info['files'].items():assert digest(root/name)==h
    hashes=load(root/'hashes.json')
    for name,h in load(SEAL)['code'].items():assert hashes[name]==h
    assert hashes[NOTE.name]==digest(NOTE)
    receipts[root.name]=digest(root/'done.json')
    return root,info


def costs():
    protocol()
    sig=load(SEAL)
    assert sig['calibration']==digest(__file__)
    total=[];receipts={};ratios=[];calls=[]
    compare={}
    for j in range(4):
        root,info=received(0,-1,j,receipts)
        z=restore(root/'cal.npz')
        device='h200' if j%2 else 'h100'
        assert device in info['device'].lower()
        assert np.array_equal(z['idx'],np.arange(TOTAL,TOTAL+CAL))
        times=np.zeros(3)
        for r in info['records']:
            i=r['side'];m=MODELS[i]
            a=np.asarray([q['seconds'] for q in r['records']])
            assert len(a)==4 and a.min()>0 and np.median(a)==r['seconds']
            assert r['model']==m and r['warm']['n']==2*BLOCK
            times[i]=r['seconds']
            scores=z['logits'+str(i)]
            answers=z['pred'+str(i)]
            assert all(q['n']==q['slots']==CAL and q['padded']==CAL*WIDTH for q in r['records'])
            assert np.array_equal(answers,scores[:,:,:2].argmax(-1))
            if m not in compare:compare[m]=(scores[0],answers[0])
            refscore,refanswer=compare[m]
            row=dict(part=j,worker=root.name,device=device,order='forward' if j<2 else 'reverse',model=m,
                   load=r['load'],n=CAL,warm=r['warm']['seconds'],seconds=times[i],per_ms=1000*times[i]/CAL,
                   maxdiff=float(abs(scores-refscore).max()),changes=int((answers!=refanswer).sum()))
            print(row)
            total.append(row)
            for q in r['records']:calls.append(dict(part=j,worker=root.name,device=device,**q))
        assert min(times)>0
        ratios.append(times/times[0])
    ratio=np.median(ratios,axis=0)
    prices=np.maximum(1,np.floor(ratio+.5)).astype(int).tolist()
    assert prices[0]==1 and sum(prices)<N/4
    print('ratios',ratio,'price',prices,'W',sum(prices[1:]))
    for file,row in [('calibration',total),('timing',calls)]:io.write('wili/'+file+'.csv',row)
    assert sum(r['changes'] for r in total)==0
    price_info=dict(seal=digest(SEAL),receipts=receipts,prices=prices,ratios=ratio.tolist(),
          calibration=digest(io.RES/'wili/calibration.csv'),timing=digest(io.RES/'wili/timing.csv'),
          controller=digest(ROOT/'src/wili_stage.py'))
    print('prices fixed',stamp(LAUNCH,price_info))


if __name__=='__main__':
    {'seal':seal,'costs':costs}[sys.argv[1]]()
