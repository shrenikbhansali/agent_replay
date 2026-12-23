"""Stage the published release in a private, per-job temporary working directory."""
import sqlite3,os,hashlib,json,sys,importlib.metadata as md
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
root=Path(os.environ['RESEARCH_ROOT'])
base=root/'.bench/ax1155'
digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def setup():
    assert md.version('appworld')=='0.1.3.post1'
    from appworld.install import install_package
    install_package()
    from appworld.download import download_data
    file=base/'data-0.1.0.bundle'
    assert digest(file)=='fd9f9608c2ec71ed0ac25c3633a738b9129a318a129e31230425b9188e508250'
    def fetch(url):
        assert url=='https://s3.us-west-2.amazonaws.com/appworld.dev/'+file.name
        return SimpleNamespace(status_code=200,content=file.read_bytes())
    assert not Path('data').exists()
    with patch('requests.get',fetch):download_data()
    from appworld import load_task_ids
    return {k:load_task_ids(k) for k in ('train','dev')}
def verify():
    ids=setup()
    from appworld.verify import verify_tasks
    r=dict(version=md.version('appworld'),files=digest(base/'SHA256SUMS'),code=digest(Path(__file__)),wrapper=digest(root/'jobs/apps1155.sh'),
        splits={k:dict(n=len(v),scenarios=len(set(t.split('_')[0]for t in v)))for k,v in ids.items()},job=os.environ['SLURM_JOB_ID'])
    print(r)
    assert verify_tasks()
    out=root/'results/program/1155'/r['job'];out.mkdir(parents=True)
    (out/'checked.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':verify()
