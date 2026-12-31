"""Check every shard of a completed measurement against its frozen inputs."""
import json,os,sys
from pathlib import Path
import numpy as np
from rank2.infer import collect,ROOT,save
from rank2.cohort import SETTINGS,FOLDS

def main(tag):
    expected=json.loads((ROOT/f'rank2/evidence/{tag}_bank.json').read_text())
    data={}
    for task in SETTINGS:
        for part in FOLDS:
            key=f'{task}_{part}'
            scores,lens,meta=collect(tag,key)
            src=expected[key]
            assert scores.shape==lens.shape==(src['rows'],64)
            assert np.all(np.isfinite(scores)) and meta['plan']['n_ok']==src['unique_token_inputs']
            assert meta['tokens']==src['total'] and meta['parity']['n']==48
            assert meta['tag']==tag and meta['role']==key
            data[key]=meta
    assert sorted(data)==sorted(expected)
    report=dict(tag=tag,roles=len(data),coverage=sum(m['plan']['n_ok'] for m in data.values()),
                peak=max(m['parity']['peak'] for m in data.values()),
                r_min=min(m['parity']['correlation'] for m in data.values()),
                n_checks=sum(m['parity']['n'] for m in data.values()))
    print(report,flush=True)
    save(Path(os.environ['RANK_PRIVATE'])/f'{tag}_inference.json',dict(summary=report,records=data))
if __name__=='__main__':main(sys.argv[1])
