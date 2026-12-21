"""Exercise the upstream public buffer loader unchanged, with its specified datasets version."""
from check501 import SRC,BASE,order,OUT,data,sha,hx,put,Path,ROOT,os,json,sys
import sqlite3
from tempfile import TemporaryDirectory
from zipfile import ZipFile
def run(work):
    manifest=ROOT/'env/forever501.wheels'
    for row in manifest.read_text().splitlines():
        key,name=row.split()
        w=ROOT/name
        assert w.suffix=='.whl'and w.parent==ROOT/'.bench/forever501' and sha(w)==key
        with ZipFile(w)as z:
            assert all('..'not in Path(k).parts and not Path(k).is_absolute()for k in z.namelist())
            z.extractall(work)
    os.environ.update(HF_DATASETS_OFFLINE='1',HF_HOME=work+'/hf',HF_DATASETS_DISABLE_PROGRESS_BARS='1')
    sys.path.insert(0,work)
    import datasets,pyarrow
    assert datasets.__version__=='4.1.1' and pyarrow.__version__=='21.0.0'
    control=OUT/'inventory.json';inv=json.loads(control.read_text())
    assert all(sha(BASE/f)==h for f,h in inv['files'].items())
    assert all(sha(data(t))==entry['sha']for t,entry in inv['tasks'].items())
    assert not (BASE/'utils/__init__.py').read_text().strip()
    sys.path.insert(0,str(BASE))
    from utils.load_data import load_memory_buffer
    assert Path(sys.modules['utils.load_data'].__file__).resolve()==BASE/'utils/load_data.py'
    report=dict(ref=sha(control),wheels=sha(manifest),script=sha(Path(__file__)),versions=[datasets.__version__,pyarrow.__version__],runs=[])
    for k in (7,8):
        actual=load_memory_buffer(k,14,str(SRC),2,work+'/cache','llama')
        ids=list(actual['id'])
        expected=inv['stages'][str(k)]
        prior=order(k)[:-1]
        keys={x['id']:t for t in prior for x in json.loads(data(t).read_text())}
        assert len(keys)==expected['stream'][-1]['prior']
        sig=hx([(keys[u],u)for u in ids])
        print('native',k,len(actual),len(set(ids)),sig,'identical',sig==expected['picked'],flush=True)
        assert len(set(ids))==len(ids)==expected['stream'][-1]['selected']and sig==expected['picked']
        report['runs'].append(dict(order=k,rows=len(actual),key=sig))
    print(put(OUT/'actual.json',report))
if __name__=='__main__':
    os.umask(0o077)
    with TemporaryDirectory()as work:run(work)
