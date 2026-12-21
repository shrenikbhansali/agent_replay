"""Static JSON for offline shop experiments. Verify two public mirrors and all git/LFS digests."""
from pathlib import Path
import hashlib,requests,time,os,sys,concurrent.futures
root=Path(__file__).resolve().parents[1]
out=root/'external'/'cl-data'/'skills'/'webshop';out.mkdir(exist_ok=True)
repos=[('YWZBrandon/webshop-data','ce990fff5aee388db2706f07820c578ab68e0453'),('HongbangYuan/webshop','0129d4a81dbdb827e76afd20a1e2c38b61098613')]
files=['items_human_ins.json','items_ins_v2_1000.json','items_shuffle_1000.json','items_ins_v2.json','items_shuffle.json']
def fetch(repo,sha):
    req=requests.get('https://huggingface.co/api/datasets/'+repo+'/revision/'+sha,params={'blobs':'true'},timeout=25)
    req.raise_for_status()
    data=req.json()
    assert data['sha']==sha and not data['gated'] and not data['private']
    (out/(repo.split('/')[0]+'.json')).write_bytes(req.content)
    return {v['rfilename']:(v['size'],v['blobId'],v.get('lfs',{}).get('sha256')) for v in data['siblings']if v['rfilename'] in files}
def transfer(name):
    total,blob,lfs=matrix[name]
    f=out/name
    start=time.monotonic()
    if not f.exists():
        tmp=f.with_suffix('.part')
        i=tmp.stat().st_size if tmp.is_file()else 0
        while i<total:
            stop=min(i+64*1024**2,total)
            for j in range(5):
                repo,sha=repos[j%len(repos)]
                url=f'https://huggingface.co/datasets/{repo}/resolve/{sha}/{name}'
                try:
                    with requests.get(url,headers={'Range':f'bytes={i}-{stop-1}'},stream=True,timeout=(15,60))as r:
                        if r.status_code==206:assert r.headers['Content-Range']==f'bytes {i}-{stop-1}/{total}',r.headers.get('Content-Range')
                        else:assert r.status_code==200 and i==0 and stop==total,r.status_code
                        segment=r.content
                        assert len(segment)==stop-i,(len(segment),stop-i)
                    with tmp.open('ab')as g:g.write(segment)
                    i=stop
                    if i//(256*1024**2)>(i-len(segment))//(256*1024**2):print(name,i,total,round(time.monotonic()-start,1),flush=True)
                    break
                except Exception as e:
                    print('retry',name,i,j,type(e).__name__,str(e).split('https')[0][:130],flush=True)
            else:raise RuntimeError((name,'range unavailable',i))
        use=tmp
    else:use=f
    assert use.stat().st_size==total
    d=hashlib.sha256()
    p=hashlib.sha1()
    p.update(f'blob {total}\x00'.encode())
    with use.open('rb')as g:
        for v in iter(lambda:g.read(2**21),b''):
            d.update(v)
            if not lfs:p.update(v)
    assert d.hexdigest()==lfs if lfs else p.hexdigest()==blob
    if use!=f:os.rename(use,f)
    print('verified',name,total,d.hexdigest(),round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    matrix=fetch(*repos[0])
    assert matrix==fetch(*repos[1]) and set(files)==set(matrix)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(transfer,files))

