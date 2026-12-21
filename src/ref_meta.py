"""Public bibliographic metadata for manuscript references. Never sends workspace text."""
from stats_io import *
from urllib.parse import quote
import requests
import concurrent.futures
import time

BASE=ROOT/'refs/meta'
ACL=dict(wmt23='2023.wmt-1.51',wmt24='2024.wmt-1.2',wmt25='2025.wmt-1.22',xie='2021.acl-long.515',
         order='2024.findings-naacl.130',muscle='2024.findings-emnlp.430',zheng='2024.acl-long.794',
         boolq='N19-1300',hellaswag='P19-1472',openbook='D18-1260',mnli='N18-1101',snli='D15-1075',
         race='D17-1082',anli='2020.acl-main.441',csqa='N19-1421',sciq='W17-4413',
         wu='2021.tacl-1.87',clinc='D19-1131',bank='2020.nlp4convai-1.5')
DOI=dict(hodges='10.1214/aoms/1177729838',sion='10.2140/pjm.1958.8.171',gill='10.2307/3318681',rounds='10.1017/fms.2025.10101',
         active_model='10.1007/s10994-024-06603-1',optimall='10.18637/jss.v114.i10',maximin='10.5705/ss.202024.0359')
ARX=dict(wang='2312.10596',matching='1710.06339',olmo='2501.00656',zephyr='2310.16944',arc='1803.05457',wino='1907.10641',zhang='1509.01626',
         berrett='2409.05729',tao='2611.28252',koch='2611.31900',aznag='2606.14690',yang='2507.16945',
         gao='2608.26638',ash='2607.08347',ok='2610.20993',stoev='1005.4344',hei1='2306.13471',hei2='2401.14100',
         kossen='2103.05331',zrnic='2403.03208',gupta='2411.03195',help='2406.08673',lora='2106.09685',dpo='2305.18290')
def fetch(k):
    if k in ACL:
        url='https://aclanthology.org/'+ACL[k]+'.bib';ext='.bib'
    elif k in DOI:
        url='https://api.crossref.org/works/'+DOI[k];ext='.json'
    else:
        url='https://arxiv.org/bibtex/'+ARX[k];ext='.bib'
    p=BASE/(k+ext)
    if p.is_file():return
    try:
        r=requests.get(url,timeout=14)
        if r.status_code!=200:raise RuntimeError(r.status_code)
        if k in DOI:
            rec=r.json()['message']
            p.write_text(json.dumps(rec,ensure_ascii=False,indent=1)+'\n')
        else:
            assert r.content.lstrip().startswith(b'@')
            p.write_bytes(r.content)
        print(k,len(r.content),flush=True)
    except Exception as e:print('ERROR',k,str(e)[:100],flush=True)

if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch,sys.argv[1:] if len(sys.argv)>1 else [*ACL,*DOI,*ARX]))
