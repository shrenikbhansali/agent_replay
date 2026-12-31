"""AceMath input enrollment without response grades or archived scalar scores."""
from rank2.cohort import ace_rows, split, FOLDS, SETTINGS, ROOT, PRIVATE
from rank2.acquire import sha
import json, os, hashlib
from pathlib import Path

BASE=ROOT/'.bench/rank2'
def stage():
    manifest=json.loads((ROOT/'rank2/evidence/ace_inputs.json').read_text())
    files={x['file']:x for x in manifest['files']}
    summary={}
    outdir=BASE/'bank'
    outdir.mkdir(mode=0o700,exist_ok=True)
    for task in SETTINGS:
        path=f'{task}/data-00000-of-00001.arrow'
        assert sha(PRIVATE/'ace'/path)==files[path]['sha256']
        raw={x['idx']:x for x in ace_rows(task,['idx','question','code'])}
        for fold in FOLDS:
            ids=split(task,fold)
            name=f'{task}_{fold}.jsonl'
            file=outdir/name
            tmp=file.with_suffix('.part')
            with tmp.open('w') as fp:
                for i in ids:
                    row=raw[i]
                    assert len(row['code'])==64 and isinstance(row['question'],str)
                    assert all(isinstance(x,str) for x in row['code'])
                    fp.write(json.dumps([row['question'],row['code']],ensure_ascii=False)+'\n')
            if file.exists():
                assert sha(file)==sha(tmp)
                tmp.unlink()
            else:
                tmp.replace(file)
            summary[name]=dict(sha256=sha(file),rows=len(ids))
            print(task,fold,len(ids))
    (Path(os.environ['RANK_PRIVATE'])/'bank.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':stage()
