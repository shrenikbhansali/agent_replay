"""Stage only named public releases. No model outcome read or computed."""
from pathlib import Path
import argparse, concurrent.futures, hashlib, os, json, time
import requests

ROOT=Path(__file__).resolve().parents[1]
PRIVATE=ROOT/'.bench/rank2/inputs'
DATA={
 'quant':('hecboar/quantized-verifiers-bon','eaa2378751bd37344cd7119283dbd63a75faa539'),
 'ace':('nvidia/AceMath-RewardBench','4dcc58ef82ddc5915be91f9b4f2c18c8b503a0e4'),
 'rb':('allenai/reward-bench-2-results','b19c7033e964187d12e74a43a07f2d727a3d37e5'),
 'strict':('staged-benchmark-2026/StrictPRMBench','555e90adc36db47019797510bf7c6fa64565d181'),
 'rbsource':('allenai/reward-bench-2','7ff08853b0d5686e79b13fda8677024f566a104a')}
def want(d,f):
    if d=='quant': return ((f.startswith('store/candidates/') and f.endswith('__eval.parquet')) or
        (f.startswith('store/scores/') and f.endswith('__bf16.parquet')) or f=='data/items.jsonl')
    if d=='ace': return ((f.startswith(('scripts/orm_eval/acemath_72b_rm/','scripts/orm_eval/acemath_7b_rm/'))
        and f.endswith('.jsonl')) or f.endswith('.arrow'))
    if d=='rbsource': return f.startswith('data/') and f.endswith('.parquet')
    if d=='rb':
        return f.startswith('eval-set-scores/') and f.endswith('.json') and f.split('/',1)[1].startswith(
            ('Skywork/Skywork-Reward-V2-','Qwen/WorldPM-','nicolinho/QRM-','internlm/internlm2-',
             'weqweasdas/RM-', 'NCSOFT/Llama-3-OffsetBias-'))
    if d=='strict':
        return f.startswith('scores/aggregation_sweep_cache/step_scores_cache/') and f.endswith('_gsm8k.jsonl')
    raise ValueError(d)

def sha(p,typ='sha256'):
    h=hashlib.new(typ)
    if typ=='sha1': h.update(f'blob {p.stat().st_size}\0'.encode())
    with p.open('rb') as reader:
        for chunk in iter(lambda:reader.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()

def fetch(req):
    d,obj=req
    ds,rev=DATA[d]
    f=obj['rfilename']
    path=PRIVATE/d/f
    assert path.is_relative_to(PRIVATE/d) and '..' not in path.parts
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    ref=obj.get('lfs',{}).get('sha256') or obj['blobId']
    algo='sha256' if len(ref)==64 else 'sha1'
    def check(p):
        if p.stat().st_size!=obj['size'] or sha(p,algo)!=ref: raise ValueError('Hub digest or size differs')
    if not path.is_file():
        for i in range(3):
            try:
                if d=='rbsource' and (local:=ROOT.parent/'research/.bench/ac1244/reward2.parquet').exists():
                    check(local)
                    path.symlink_to(local)
                    break
                with requests.get('https://huggingface.co/datasets/'+ds+'/resolve/'+rev+'/'+f,
                        stream=True, timeout=(10,120)) as r:
                    r.raise_for_status()
                    with tmp.open('wb') as fp:
                        for chunk in r.iter_content(1<<20): fp.write(chunk)
                check(tmp)
                tmp.replace(path)
                break
            except (requests.RequestException,ValueError) as e:
                if i==2: raise RuntimeError(f'{d} {f} {type(e).__name__}') from None
                time.sleep(2**i)
    check(path)
    print('verified',d,f,flush=True)
    return {'file':f,'bytes':obj['size'],'sha256':sha(path)}

def main(groups):
    os.umask(0o077)
    for d in groups:
        ds,rev=DATA[d]
        r=requests.get('https://huggingface.co/api/datasets/'+ds+'/revision/'+rev+'?blobs=true',timeout=40)
        r.raise_for_status()
        doc=r.json()
        assert doc['sha']==rev
        entries=[(d,obj) for obj in doc['siblings'] if want(d,obj['rfilename'])]
        print(d,len(entries),'files',sum(o['size'] for _,o in entries),'bytes',flush=True)
        assert entries
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            files=sorted(pool.map(fetch,entries),key=lambda x:x['file'])
        manifest=dict(dataset=ds,revision=rev,files=files)
        dest=ROOT/f'rank2/evidence/{d}_inputs.json'
        if dest.exists(): assert json.loads(dest.read_text())==manifest
        else: dest.write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('groups',nargs='+',choices=DATA.keys())
    main(**vars(p.parse_args()))
