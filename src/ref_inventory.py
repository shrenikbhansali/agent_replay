"""Read public research papers for detailed local comparison."""
import hashlib,os,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests,subprocess
OUT=Path(__file__).resolve().parents[1]/'refs'
URLS={'coarse':'https://proceedings.mlr.press/v134/fotakis21a/fotakis21a.pdf',
'coda':'https://proceedings.neurips.cc/paper/2020/file/294e09f267683c7ddc6cc5134a7e68a8-Paper.pdf',
'banking77':'https://aclanthology.org/2020.nlp4convai-1.5.pdf',
'clinc':'https://aclanthology.org/D19-1131.pdf',
'kgconf':'https://aclanthology.org/2026.findings-aacl.225.pdf',
'law':'https://aclanthology.org/2026.aacl-long.42.pdf'}
for id in '2410.10796 2411.02688 2611.19859 2611.40555 2612.00604 2612.18963 2609.38866 2609.11572 2611.39662 2609.34313 2605.06527 2609.33517 2605.23497 2205.05055 2108.09805'.split():
    URLS[id]='https://arxiv.org/pdf/'+id
def get(kv):
    k,url=kv
    dest=OUT/(k+'.pdf')
    try:
        if not dest.is_file():
            r=requests.get(url,timeout=45)
            r.raise_for_status()
            if not r.content.startswith(b'%PDF'):raise ValueError('wrong format')
            dest.write_bytes(r.content)
        subprocess.run(['pdftotext','-layout',str(dest),str(dest.with_suffix('.txt'))],check=True,stderr=subprocess.DEVNULL)
        print(k,url,hashlib.sha256(dest.read_bytes()).hexdigest(),dest.stat().st_size,flush=True)
    except Exception as e:print('FAILED',k,str(e)[:120],flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as ex:list(ex.map(get,URLS.items()))
