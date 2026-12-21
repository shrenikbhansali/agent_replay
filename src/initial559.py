"""Count task metadata from the initial training table only, without reading text, labels or other splits."""
import sqlite3,sys,os,re,collections
from trace499 import ROOT,sha,put,Path,json
from tempfile import TemporaryDirectory
from zipfile import ZipFile
def main(work):
    from orders559 import COMMIT
    wheels=ROOT/'env/forever501.wheels'
    for line in wheels.read_text().splitlines():
        digest,path=line.split()
        f=ROOT/path
        if not f.name.startswith(('numpy-','pyarrow-')):continue
        assert f.parent==ROOT/'.bench/forever501'and sha(f)==digest
        with ZipFile(f)as z:
            assert all('..'not in Path(v).parts and not Path(v).is_absolute()for v in z.namelist())
            z.extractall(work)
    sys.path.insert(0,work)
    import pyarrow as pa
    assert pa.__version__=='21.0.0'
    path=ROOT/'external/cl-data/initial559.arrow'
    assert sha(path)=='41e6211c246a2a4d50e13eca59c3f7f4cfe995c972d35355538224465290e350'
    ref=ROOT/'results/program/559/orders.json'
    seen=json.loads(ref.read_text())
    assert seen['commit']==COMMIT
    count=collections.Counter()
    with pa.memory_map(str(path),'r')as buf:
        tab=pa.ipc.open_stream(buf)
        for block in tab:
            count.update(block.column('Task').to_pylist())
    items={int(re.match(r'^task([0-9]+)_',name)[1]):n for name,n in count.items()}
    assert len(items)==len(count)
    overlap=seen['long']['initial']
    summary=dict(rows=sum(count.values()),tasks=len(count),minimum=min(count.values()),maximum=max(count.values()),
                 shared={str(i):items.get(i,0)for i in overlap},
                 cap={str(k):dict(n=sum(min(k,x)for x in items.values()),in_stream=sum(min(k,items.get(i,0))for i in overlap))for k in (10,50)})
    print(summary,flush=True)
    print('done',put(ref.parent/'initial.json',dict(summary=summary,table=sha(path),orders=sha(ref),source=sha(Path(__file__)),
          counts=count,tools=sha(wheels),job=os.environ['SLURM_JOB_ID'])))
if __name__=='__main__':
    os.umask(0o077)
    with TemporaryDirectory()as tmp:main(tmp)
