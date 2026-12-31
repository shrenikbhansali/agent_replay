"""Cross-check bootstraps and deliberate stress settings, including their provenance."""
from pathlib import Path
from rank2.source_transfer import ROOT,sha,TASKS
import sys,json,shutil
import numpy as np

def check(job,kind):
    top=ROOT/'.bench/rank2'
    log,=(top/'logs').glob(f'*-{job}.log')
    assert f'COMPLETE {job}' in log.read_text()
    out=ROOT/'rank2/evidence/transfer'
    assert kind in ('stress','transfer_boot')
    for task in TASKS:
        p=top/job/f'{task}_{kind}.json'
        rec=json.loads(p.read_text());m=json.loads((out/f'{task}_transfer.json').read_text())
        assert rec['job']==job and rec['task']==task and rec['input']==m['input']['sha256'] and rec['test']==m['target']['sha256'] and rec['lock']==m['lock']
        j=m['curve']['j']
        if kind=='transfer_boot':
            assert rec['sha256']==sha(p.with_suffix('.npz'))
            with np.load(p.with_suffix('.npz')) as f:
                u=f['test'];freq=f['prob']
                assert freq.shape==(2048,2,j) and rec['inner']==1024 and rec['outer']==2048
                np.testing.assert_equal((1024*freq)%1,0)
                np.testing.assert_equal(freq.sum(2),1.)
                assert freq.min()>=0 and 0<=u.min()<=u.max()<=1
                v=(freq*u[:,None,:]).sum(2)
                gain=np.diff(v,axis=1)[:,0]
                np.testing.assert_allclose(gain,f['joint'],atol=1e-14)
                np.testing.assert_allclose(u.max(1)[:,None]-v,f['regret'],atol=1e-14)
                e=np.quantile(gain,[.00625,.99375])
                np.testing.assert_allclose(e,rec['joint']['ci9875'],atol=1e-14)
                print(task,'gain / 98.75% / half / rms inner SE',np.round(100*np.r_[m['results']['96']['primary']['gain'],e,rec['half']['ci9875'],rec['rms_inner_se']],4))
        else:
            assert rec['questions']==min(96,rec['eligible'])
            assert rec['trials']*rec['reps']==16384
            for key in ['shift','selection_shift']:
                q=rec[key]
                assert q['n']>0
                for name,row in q['means'].items():
                    assert len(row)==j and 0<=min(row)<=max(row)<=1
                    assert [i for i,v in enumerate(row) if v>=max(row)-1e-12]==q['leaders'][name]
                    for alt,ids in q['leaders'].items():
                        assert abs(q['loss'][name][alt]-(max(row)-np.mean([row[i] for i in ids])))<1e-12
            r=rec['rematch']['same_endpoints']['mean']
            assert 0<=r[1]<=r[0]<=1 and abs(r[3])<=r[1]+1e-12
            print(task,'rematching',rec['eligible'],rec['questions'],np.round(np.array(r[:2])*100,3),'shift',rec['shift']['n'],rec['shift']['leaders'])
        shutil.copyfile(p,out/p.name)
if __name__=='__main__':check(*sys.argv[1:])
