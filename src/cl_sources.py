"""Private, non-executable source snapshots with git object checks. Never import downloaded code."""
from pathlib import Path
import json,os,re,subprocess,sys,hashlib
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]/'external'/'cl-code'
def git(*args,where=ROOT):
    env=dict(os.environ,GIT_TERMINAL_PROMPT='0',GIT_CONFIG_NOSYSTEM='1',GIT_CONFIG_GLOBAL='/dev/null',GIT_LFS_SKIP_SMUDGE='1')
    return subprocess.check_output(['git','-c','core.hooksPath=/dev/null',*args],cwd=where,env=env,timeout=240)
def acquire(name):
    repo,sep,rev=name.partition('@')
    assert re.fullmatch(r'[\w.-]+/[\w.-]+',repo) and '..' not in repo and (not sep or re.fullmatch('[a-f0-9]{40}',rev))
    slug=repo.replace('/','--')
    folder=ROOT/slug
    url='https://github.com/'+repo+'.git'
    meta=ROOT/(slug+'.json')
    if meta.is_file():
        assert not rev or json.loads(meta.read_text())['commit']==rev
        print('retained',repo);return
    if not folder.exists():
        git('clone','-q','--no-checkout','--no-tags','--depth=1',url,slug)
    assert git('remote','get-url','origin',where=folder).decode().strip()==url
    ref=git('rev-parse','HEAD',where=folder).decode().strip()
    if rev and ref!=rev:
        git('fetch','--depth=1','--no-tags','origin',rev,where=folder)
        ref=rev
    tree=git('ls-tree','-r','-z',ref,where=folder)
    files={}
    for f in tree.split(b'\0')[:-1]:
        info,rel=f.decode().split('\t',1)
        mode,typ,sha=info.split()
        parts=Path(rel).parts
        assert '..' not in parts and '.git' not in parts and not Path(rel).is_absolute()
        if typ!='blob' or mode not in ('100644','100755'):continue
        if Path(rel).suffix.lower() not in ('','.md','.txt','.py','.sh','.json','.yml','.yaml','.toml','.csv','.tsv','.rst','.jsonl','.cfg','.jinja','.ini','.ipynb','.js','.ts','.bib','.tex','.cff','.in','.example'): continue
        if len(parts)>12:continue
        files[rel]=sha
    inp=''.join(sha+'\n'for sha in files.values()).encode()
    with subprocess.Popen(['git','cat-file','--batch'],cwd=folder,stdin=subprocess.PIPE,stdout=subprocess.PIPE)as p:
        for rel,sha in files.items():
            p.stdin.write((sha+'\n').encode());p.stdin.flush()
            read_sha,kind,n=p.stdout.readline().split()
            assert sha==read_sha.decode() and kind==b'blob'
            b=p.stdout.read(int(n))
            assert p.stdout.read(1)==b'\n'
            assert hashlib.sha1(b'blob '+n+b'\0'+b).hexdigest()==sha
            target=folder/rel
            if target.exists():assert target.read_bytes()==b
            else:
                target.parent.mkdir(exist_ok=True,parents=True)
                target.write_bytes(b)
                target.chmod(0o600)
        p.stdin.close()
        assert p.wait()==0
    d=dict(repo=repo,url=url,commit=ref,git_tree=git('rev-parse',ref+'^{tree}',where=folder).decode().strip(),
           date=git('log','-1','--format=%cI',ref,where=folder).decode().strip(),materialized=files)
    meta.write_text(json.dumps(d,indent=2)+'\n')
    print(repo,ref,d['date'],len(files),[k for k in files if k.lower().startswith('license')],flush=True)
if __name__=='__main__':
    names=sys.argv[1:]or'cmnfriend/O-LoRA RamiroNB/slice thaihungle/ProCL RL-MIND/Harness-Continual-Learning anotherbricki/Living-Harness missswiftie/Knowledge-Interaction-in-CL wyy-code/GCWM liyuxuan-github/PaLoRA iLearn-Lab/ICLR26-SplitLoRA kortukov/realistic_knowledge_conflicts'.split()
    ROOT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(3)as e:list(e.map(acquire,names))

