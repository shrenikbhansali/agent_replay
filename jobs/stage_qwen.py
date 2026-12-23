"""Stage a public pinned Qwen benchmark checkpoint on a research host."""
import argparse,hashlib,json,os,re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REVISIONS={'qwen3':('Qwen/Qwen3-8B','b968826d9c46dd6066d109eabc6255188de91218',16397431693)}
def metadata(tag):
    repo,rev,n=REVISIONS[tag]
    url=f'https://huggingface.co/api/models/{repo}/tree/{rev}'
    tree=json.loads(subprocess.check_output(['curl','-fsSL','--retry','3','--max-time','60',url]))
    pick={x['path']:x for x in tree if re.fullmatch(
        r'(?:config\.json|generation_config\.json|merges\.txt|vocab\.json|tokenizer(?:_config)?\.json|'
        r'model\.safetensors\.index\.json|model-\d{5}-of-\d{5}\.safetensors)',x['path'])}
    assert sum(x['size']for x in pick.values())==n and 'model.safetensors.index.json'in pick
    return repo,rev,pick
def stage(tag):
    os.umask(0o077)
    repo,rev,pick=metadata(tag)
    base=ROOT/'models'/tag;base.mkdir(parents=True,exist_ok=True)
    files={}
    for name,x in sorted(pick.items(),key=lambda it:it[1]['size']):
        target=base/name;dest=target if target.exists()else base/(name+'.partial')
        print('staging',tag,name,x['size'],flush=True)
        if not dest.exists()or dest.stat().st_size<x['size']:
            assert dest!=target
            subprocess.run(['curl','-fsSL','--connect-timeout','15','--max-time','1800','--retry','4',
                            '--retry-delay','3','-C','-','-o',str(dest),
                            f'https://huggingface.co/{repo}/resolve/{rev}/{name}'],check=True)
        assert dest.stat().st_size==x['size'],name
        with dest.open('rb')as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        if 'lfs'in x:assert x['lfs']['oid']==digest
        else:assert hashlib.sha1(b'blob '+str(x['size']).encode()+b'\0'+dest.read_bytes()).hexdigest()==x['oid']
        files[name]=dict(bytes=x['size'],sha256=digest)
        if dest!=target:
            assert not target.exists()
            dest.rename(target)
    weights=set(json.loads((base/'model.safetensors.index.json').read_text())['weight_map'].values())
    assert weights=={k for k in pick if k.endswith('.safetensors')}
    cfg=json.loads((base/'config.json').read_text())
    assert cfg['model_type']=='qwen3'
    manifest=dict(repo=repo,revision=rev,files=files,model_type=cfg['model_type'])
    target=ROOT/'env'/(tag+'.json')
    if target.exists():assert json.loads(target.read_text())==manifest
    else:
        with target.open('x')as f:json.dump(manifest,f,indent=2);print(file=f)
    print('pinned',repo,rev,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tag',choices=list(REVISIONS))
    stage(parser.parse_args().tag)
