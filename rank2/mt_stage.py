"""Select MTME public source panels without evaluating or displaying scores."""
from pathlib import Path
from collections import Counter
import os,json,tarfile
from rank2.acquire import ROOT,sha

DATA=ROOT/'.bench/rank2/mt-doc'
URL='https://data.statmt.org/wmt26/mt-metrics-eval-v2.tgz'
CODE='68a481aea1a787392d55af8f76ac8ef40c5f4664'
def keep(s):
    if len(s)<4 or s[0]!='mt-metrics-eval-v2' or s[1] not in ('wmt23','wmt24','wmt25'):return False
    folder=s[2];key=s[3].split('.')[0]
    if s[1]=='wmt23' and key not in ('en-de','he-en','zh-en'):return False
    if folder=='human-scores':return s[-1].endswith(('.mqm.seg.score','.esa.seg.score','.da-sqm.seg.score'))
    if folder=='metric-scores':return s[-1].endswith(('.seg.score',))
    return folder in ('sources','documents','system-outputs','references')
def main():
    stage=Path(os.environ['RANK_PRIVATE'])
    archive=DATA/'mtme.tar.gz'
    info=dict(job=os.environ['SLURM_JOB_ID'],url=URL,bytes=archive.stat().st_size,source=sha(archive),
       revision=CODE,program=sha(Path(__file__)),inventory={})
    assert info['bytes']==int('36579a46',16)
    hist=Counter()
    with tarfile.open(archive,'r|gz') as tar:
        for m in tar:
            s=m.name.split('/')
            if not m.isfile() or not keep(s):continue
            assert all(k not in ('.','..','') for k in s) and 0<=m.size<100000000
            path=stage.joinpath(*s[1:])
            path.parent.mkdir(exist_ok=True,parents=True)
            with tar.extractfile(m) as inp,path.open('xb') as out:
                out.write(inp.read())
            assert path.stat().st_size==m.size
            hist[s[1]+' '+s[2]]+=1
            info['inventory'][str(path.relative_to(stage))]=dict(sha=sha(path),size=m.size)
    print(hist,info['bytes'],info['source'])
    assert all(hist[f'wmt{year} '+folder] for year in (23,24,25) for folder in ('metric-scores','human-scores','documents'))
    (stage/'mt_stage.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
