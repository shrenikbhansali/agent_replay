"""Keep public UserToolBench data at an immutable revision for inspection."""
from pathlib import Path
import requests,json,hashlib
from concurrent.futures import ThreadPoolExecutor
REPO='XuexiongYin/UserToolBench'
REV='a5d5bb4f15b931410fffce7334ecdd062436545d'
LOCAL=Path(__file__).resolve().parents[1]/'external'/'cl-data'/'UserToolBench'
def acquire(name):
    path=LOCAL/name
    if not path.exists():
        resp=requests.get('https://huggingface.co/datasets/'+REPO+'/resolve/'+REV+'/'+name,timeout=45)
        resp.raise_for_status()
        content=resp.content
        if name.endswith('.jsonl'):
            assert all(isinstance(json.loads(line),dict)for line in content.splitlines())
        else:assert b'UserToolBench'in content
        with path.open('xb')as f:f.write(content)
    return dict(name=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),size=path.stat().st_size)
if __name__=='__main__':
    LOCAL.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(3)as t:
        files=list(t.map(acquire,['README.md']+[f'persona{i}.jsonl' for i in range(1,11)]))
    meta=dict(repo=REPO,revision=REV,license='cc-by-nc-4.0',files=files)
    path=LOCAL/'source.json'
    if path.exists():assert json.loads(path.read_text())==meta
    else:path.write_text(json.dumps(meta,indent=2))
    print(REPO,REV,len(files),sum(v['size']for v in files))
