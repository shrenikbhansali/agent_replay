"""Striped download of an ungated static checkpoint. Check each HTTP range; caller checks full hash."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time
import requests


def stream(url, target: Path, size, threads=6, stride=32*1024*1024):
    partial=target.stat().st_size if target.exists() else 0
    pieces=target.with_name(target.name+'.ranges')
    pieces.mkdir(exist_ok=True)
    first=pieces/'first'
    if not first.exists():
        first.write_text(str(partial))
    start=int(first.read_text())
    assert start<=partial<=size
    if partial==size:
        return
    def download(i):
        n=min(stride,size-i)
        path=pieces/str(i)
        if path.exists() and path.stat().st_size==n:
            return path
        for t in range(6):
            try:
                with requests.get(url, headers={'Range':f'bytes={i}-{i+n-1}'},timeout=(16,90),stream=True) as r:
                    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {i}-{i+n-1}/{size}':
                        raise IOError(f'invalid range {r.status_code} {r.headers.get("Content-Range")}')
                    with open(path,'wb') as f:
                        for b in r.iter_content(2**20):
                            f.write(b)
                    if path.stat().st_size!=n:raise IOError('incorrect size')
                return path
            except Exception as e:
                if t==5:raise RuntimeError(f'unavailable range {i} ({type(e).__name__})') from None
                time.sleep(2**t)
    offsets=list(range(start,size,stride))
    with ThreadPoolExecutor(max_workers=threads) as pool:
        paths=list(pool.map(download,offsets))
    with target.open('r+b' if target.exists() else 'wb') as f:
        f.seek(start)
        for p in paths:
            with p.open('rb') as src:
                for b in iter(lambda:src.read(4*1024*1024),b''):
                    f.write(b)
    assert target.stat().st_size==size
    for p in paths+[first]:
        p.unlink()
    pieces.rmdir()
