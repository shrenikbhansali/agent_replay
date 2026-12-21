"""List specific prerequisite-complete requests for the already planned studies.

The default is read-only. A named tag makes one finite invocation of bundle.py.
There is no background submission or polling. Work not explicitly named waits.
"""
from cl_batch import ROOT,transaction
import argparse,json,shlex,subprocess,sys,functools
@functools.lru_cache(None)
def parent_ready(m,s,h,k):
    parent='initial'if k in ('steady','shuffle')else 'shuffle'
    files=list((ROOT/'runs').glob(f'calls_{m}_{s}_{h}_{parent}_*/complete.json'))
    if not files:return False
    f,=files
    rules=json.loads(f.read_text())
    assert [rules[t]for t in ('model','seed','h','stage')]==[m,int(s),int(h),parent]
    return True
@functools.lru_cache(None)
def call_stages():
    return {p.name.rsplit('_',1)[0]for p in (ROOT/'runs').glob('calls_*')if(p/'complete.json').is_file()}
def enabled(cmd):
    if cmd.startswith('src/cl_notes_qeval.py'):
        _,m,s=shlex.split(cmd)
        return (ROOT/f'results/cl/notes_questions/notesreader_{m}_{s}/tokens.json').is_file()
    if cmd.startswith('src/cl_notes_train.py'):
        _,m,s,h,k=shlex.split(cmd)
        if not (ROOT/'notes/214_audit.md').is_file():return False
        if k=='initial':return True
        parent='initial' if k in ('steady','shuffle')else 'shuffle'
        pp=list(ROOT.glob(f'runs/notes_{m}_{s}_{h}_{parent}_*/complete.json'))
        if not pp:return False
        f,=pp;d=json.loads(f.read_text())
        assert [d[t]for t in ('model','seed','h','stage')]==[m,int(s),int(h),parent]
        return True
    if cmd.startswith('src/cl_sourcekey_train.py'):
        _,m,s,h,b,f,r=shlex.split(cmd)
        if not (ROOT/'notes/210_audit.md').is_file():return False
        parent={'retain':'initial','recover':'shuffle'}[b]
        return f'calls_{m}full_{s}_{h}_{parent}' in call_stages()
    if cmd.startswith('src/cl_speak_eval.py'):
        _,m,s=shlex.split(cmd)
        if not (ROOT/'results/cl/calls_feed/override_proof.json').is_file():return False
        return all(f'calls_{m}_{s}_{h}_{k}'in call_stages()for h in (0,1)
            for k in ('initial','shuffle','familiar','fresh'))
    if cmd.startswith('src/cl_ground_train.py'):
        sys.path.insert(0,str(ROOT/'src')) if str(ROOT/'src')not in sys.path else None
        from cl_ground import PARENT, CHECK
        _,m,s,k=shlex.split(cmd)
        if not CHECK.is_file() or not (ROOT/'notes/206_audit.md').is_file():return False
        if k not in PARENT:return True
        files=list((ROOT/'runs').glob(f'ground_{m}_{s}_{PARENT[k]}_*/complete.json'))
        if not files:return False
        f,=files
        d=json.loads(f.read_text())
        assert [d[t]for t in ('model','seed','stage')]==[m,int(s),PARENT[k]]
        return True
    if cmd.startswith(('src/cl_calls_train.py','src/cl_full_train.py')):
        script,m,s,h,k=shlex.split(cmd)
        if script=='src/cl_full_train.py':m+='full'
        return k=='initial'or parent_ready(m,s,h,k)
    return True

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('tag',nargs='?')
    cli.add_argument('studies',nargs='*')
    cli.add_argument('--count',type=int,default=22)
    cli.add_argument('--reserve',type=int,default=0)
    z=cli.parse_args()
    q,done=transaction()
    plans=json.loads((ROOT/'jobs/pending_manifest.json').read_text())
    print('active',q['total'],'gpu',q['gpu'],'room',q['room'],flush=True)
    items=[]
    assert not z.tag or z.studies
    for scope in z.studies or list(plans):
        code,*parts=scope.split(':')
        part=plans[code]
        start=int(parts[0]or 0)if parts else 0
        stop=int(parts[1]or len(part))if len(parts)>1 else len(part)
        waiting=0;ready=0
        for i in range(start,min(stop,len(part))):
            cmd=part[i][3]
            if cmd in done:continue
            waiting+=1
            if enabled(cmd):
                items.append(f'{code}:{i}:{i+1}')
                done.add(cmd)
                ready+=1
        if waiting:print(scope,ready,'ready of',waiting,flush=True)
    if z.tag and items and q['room']:
        args=[sys.executable,'jobs/bundle.py',z.tag,*items,'--count',str(z.count),'--reserve',str(z.reserve)]
        subprocess.run(args,check=True)
if __name__=='__main__':main()
