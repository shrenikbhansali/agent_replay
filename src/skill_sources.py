"""Verified public scholarly data, no remote code or extraction of unknown paths."""
from cl_data_info import DEST,ROOT
from model_fetch import CURL,digest
from pathlib import Path
import re,json,subprocess,zipfile
HUB=['xlangai/spider','HAL-9001/spider-databases']
def get(repo):
    f=DEST/(repo.replace('/','--')+'.json')
    c=json.loads(f.read_text())
    assert c['repo']==repo and re.fullmatch('[a-f0-9]{40}',c['rev'])
    folder=DEST/'spider';folder.mkdir(exist_ok=True)
    for row in c['files']:
        n=row['rfilename']
        if not (n=='spider_data.zip'or re.fullmatch(r'spider/(train|validation)-00000-of-00001.parquet',n)):continue
        url='https://huggingface.co/datasets/'+repo+'/resolve/'+c['rev']+'/'+n
        out=folder/Path(n).name
        part=out.with_suffix('.partial')
        if not out.exists():
            subprocess.run(CURL+['--output',str(part),url],check=True)
        else:part=out
        _,sha=digest(part)
        assert part.stat().st_size==row['size']and sha==row['lfs']['sha256']
        if part!=out:part.replace(out)
        print(repo,n,row['size'],sha,flush=True)
        if n.endswith('.zip'):
            with zipfile.ZipFile(out) as z:
                files=z.namelist()
                assert all(not Path(x).is_absolute()and '..'not in Path(x).parts for x in files)
                print('database count',sum(x.endswith('.sqlite')for x in files))
                print('keys',sorted({Path(x).name for x in files if x.endswith('.json')})[:10])
if __name__=='__main__':
    for repo in HUB:get(repo)
