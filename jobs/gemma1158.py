"""Stage one public Gemma checkpoint, validating the artifacts against its pinned repository revision."""
from pathlib import Path
import subprocess,hashlib,json,os
root=Path(__file__).resolve().parents[1]
repo='google/gemma-4-12B-it'
rev='43c9d014b231474fa7212dbb48a762566c2b255d'
tag='gemma412'
def get(url,dest):
    if not dest.exists():
        subprocess.run(['curl','-fLsS','--retry','3','--retry-delay','3','--connect-timeout','10','--max-time','2400','-C','-','-o',str(dest)+'.partial',url],check=True)
        Path(str(dest)+'.partial').rename(dest)
def stage():
    os.umask(0o077)
    base=root/'models'/tag
    base.mkdir(parents=True,exist_ok=True)
    meta=json.loads(subprocess.check_output(['curl','-fLsS','--max-time','20','https://huggingface.co/api/models/'+repo+'/tree/'+rev]))
    files={}
    for x in sorted(meta,key=lambda y:y['size']):
        name=x['path']
        if name not in {'config.json','generation_config.json','chat_template.jinja','processor_config.json','tokenizer.json','tokenizer_config.json','model.safetensors'}:continue
        print('fetch',name,x['size'],flush=True)
        dest=base/name
        get('https://huggingface.co/'+repo+'/resolve/'+rev+'/'+name,dest)
        assert dest.stat().st_size==x['size']
        with dest.open('rb')as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        if 'lfs'in x:assert x['lfs']['oid']==digest
        else:assert hashlib.sha1(b'blob '+str(x['size']).encode()+b'\0'+dest.read_bytes()).hexdigest()==x['oid']
        files[name]=dict(bytes=x['size'],sha256=digest)
    assert len(files)==7 and files['model.safetensors']['sha256']=='5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d'
    with (root/'env'/(tag+'.json')).open('x')as f:json.dump(dict(repo=repo,revision=rev,model_type='gemma4_unified',files=files),f,indent=2)
if __name__=='__main__':stage()
