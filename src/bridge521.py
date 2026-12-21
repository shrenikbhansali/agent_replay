"""JSON-only adapter for an isolated local WebShop text simulator."""
import sqlite3,os,sys,socket,subprocess,tempfile,time,contextlib
from trace499 import ROOT,Path,sha,hx,json,put
BASE=ROOT/'results/program/521'
PLAN=ROOT/'notes/521_pre.md'
REF=ROOT/'results/program/508/replay.json'
PACK=ROOT/'.bench/shop/runtime7798824.tar'
PY=Path('/usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3')
CODE=ROOT/'src/site521.py'
PUBLIC=ROOT/'.bench/shop/corpus_full/train_public.json'
SPLIT=BASE/'split.json'
PROOF=BASE/'verified.json'
def load(f):return json.loads(f.read_text())
def files():return [Path(__file__),CODE,REF,PLAN,ROOT/'env/shop-7798824.sha256',PUBLIC]
def pins():return {str(f.relative_to(ROOT)):sha(f)for f in files()}
def panels():
    verified=load(PROOF)
    assert verified['pins']==pins()and verified['n']==256 and sha(SPLIT)==verified['split']
    return load(SPLIT)['groups']
class TextShop:
    def __init__(self,loc,mode):
        sig,filename=(ROOT/'env/shop-7798824.sha256').read_text().split()
        assert ROOT/filename==PACK and sha(PACK)==sig
        envdir=Path(loc)/'env';envdir.mkdir()
        subprocess.run(['tar','xf',str(PACK),'-C',str(envdir)],check=True)
        env=dict(os.environ);env.update(TMPDIR=loc,PYTHONPATH=':'.join(map(str,[envdir,ROOT/'src',ROOT/'external/cl-code/princeton-nlp--WebShop'])),
           PYTHONHASHSEED='0',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',OPENBLAS_NUM_THREADS='1',
           OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',CUDA_VISIBLE_DEVICES='')
        for key in ('PYTHONHOME','LD_PRELOAD'):env.pop(key,None)
        self.conn,b=socket.socketpair();self.conn.settimeout(240)
        self.f=self.conn.makefile('rb')
        self.proc=subprocess.Popen([str(PY),'-S',str(CODE),str(b.fileno()),mode],env=env,pass_fds=(b.fileno(),),stdin=subprocess.DEVNULL)
        b.close()
        try:self.info=self.get()
        except BaseException:self.cleanup();raise
        self.summary=None
    def cleanup(self):
        self.f.close();self.conn.close()
        try:self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.terminate();self.proc.wait(timeout=10)
    def get(self):
        raw=self.f.readline()
        if not raw:raise RuntimeError('WebShop worker EOF')
        ok,x=json.loads(raw)
        if not ok:raise RuntimeError(x)
        return x
    def send(self,tag,items):
        self.conn.sendall((json.dumps([tag,items],separators=(',',':'))+'\n').encode())
        return self.get()
    def start(self,keys):
        out=self.send('reset',keys)
        assert len(out)==len(keys)
        return out
    def step(self,items):
        out=self.send('turn',list(items.items()))
        assert [i for i,row in out]==list(items)
        return dict(out)
    def close(self):
        try:self.summary=self.send('close',[])
        finally:self.cleanup()
        assert self.proc.returncode==0
@contextlib.contextmanager
def shop(test=False):
    if not test:panels()
    with tempfile.TemporaryDirectory()as loc:
        w=TextShop(loc,'test'if test else 'run')
        try:yield w
        except BaseException:w.cleanup();raise
        else:w.close()
def verify():
    tic=time.monotonic()
    ref=load(REF)['tests'];assert len(ref)==256
    checks=[];steps=0
    with shop(True)as w:
        print('ready',w.info['time'],flush=True)
        for j in range(0,256,32):
            group=ref[j:j+32]
            reset=w.start([x['u']for x in group])
            for r,(obs,menu,reward,done)in zip(group,reset):
                assert hx([obs,menu])==r['first']and reward==0 and not done
            for t in range(max(len(x['trace'])for x in group)):
                cmd={i:r['trace'][t][0]for i,r in enumerate(group)if len(r['trace'])>t}
                for i,(obs,menu,reward,done)in w.step(cmd).items():
                    rec=[cmd[i],hx([obs,menu]),reward,done]
                    assert rec==group[i]['trace'][t],(j+i,t,hx(rec))
                    steps+=1
            checks.append(hx(group));print('matched',j+32,steps,round(time.monotonic()-tic,1),flush=True)
    assert w.summary==dict(n=256,actions=1892,settled=256)and steps==1892
    split=load(SPLIT)
    assert hx(dict(groups=split['groups'],stats=split['stats']))==w.info['partition']
    print(put(PROOF,dict(n=256,checks=checks,split=sha(SPLIT),pins=pins(),job=os.environ['SLURM_JOB_ID'],
                             wall=time.monotonic()-tic,meta=w.info,measures=w.summary)))
if __name__=='__main__':
    os.umask(0o077);verify()
