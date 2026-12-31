"""Verify private panel files before exposing them to downstream analysis."""
from pathlib import Path
import os,sys,json,shutil
from rank2.acquire import ROOT,sha

def check(job,part,tasks):
    base=ROOT/'.bench/rank2'
    public=ROOT/'rank2/evidence/measurement'
    directory=base/'panels'
    source=base/str(int(job))
    log,=(base/'logs').glob(f'*-{job}.log')
    assert f'COMPLETE {job}' in log.read_text()
    for task in tasks:
        name=task+'_'+part
        info=json.loads((source/(name+'.json')).read_text())
        expected=json.loads((ROOT/'rank2/evidence/labels.json').read_text())[task][part]
        assert info['task']==task and info['part']==part
        assert info['n']==expected['n'] and not info['label_conflicts']
        from rank2.source_transfer import TASKS,predict,source as source_task
        if task in TASKS:
            forecasts=json.loads((ROOT/'prereg/rank2_transfer_source.json').read_text())
            assert forecasts==predict()
            models=forecasts['sources'][source_task(task)]['models']
        else:
            models=json.loads((ROOT/'prereg/rank2_forecasts.json').read_text())['panels'][task]['models']
        assert info['models']==models and info['j']==len(models)
        for ext in ['.npz','.json']:
            p=source/(name+ext)
            target=directory/p.name
            assert p.is_file() and p.stat().st_size>0
            if target.exists():assert target.resolve()==p.resolve()
            else:target.symlink_to(Path('..')/source.name/p.name)
            if ext=='.json':
                dest=public/p.name
                if dest.is_file():assert sha(p)==sha(dest)
                else:shutil.copy(p,dest)
        print(name,info['n'],info['j'],info['sha256'][:12])
if __name__=='__main__':check(sys.argv[1],sys.argv[2],sys.argv[3:])
