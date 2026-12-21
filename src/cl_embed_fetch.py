"""Pinned encoder snapshots for local retrieval baselines. No remote code."""
from model_fetch import download,digest,MODELS,ROOT,CURL
import subprocess,json,sys
CHOICES={'e5base':('intfloat/e5-base-v2','f52bf8ec8c7124536f0efb74aca902b2995e5bcd'),
         'minilm':('sentence-transformers/all-MiniLM-L6-v2','1110a243fdf4706b3f48f1d95db1a4f5529b4d41')}
def fetch(name):
    MODELS.update(CHOICES)
    download(name)
    repo,rev=MODELS[name]
    where=ROOT/'env'/f'{name}.json'
    info=json.loads(where.read_text())
    obj=json.loads(subprocess.check_output(CURL+[f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true']))
    assert obj['sha']==rev and obj['config']['model_type']=='bert'
    for item in obj['siblings']:
        f=item['rfilename']
        if f not in ('vocab.txt','sentence_bert_config.json'):continue
        path=ROOT/'models'/name/f
        if not path.exists():
            subprocess.run(CURL+['--output',str(path),f'https://huggingface.co/{repo}/resolve/{rev}/{f}'],check=True)
        obj_sha,sha=digest(path)
        assert obj_sha==item['blobId']and path.stat().st_size==item['size']
        info['files'][f]={'bytes':item['size'],'sha256':sha}
    where.write_text(json.dumps(info,indent=2)+'\n')
    print('complete',name,info['revision'],len(info['files']))
if __name__=='__main__':
    for n in sys.argv[1:]or list(CHOICES):fetch(n)
