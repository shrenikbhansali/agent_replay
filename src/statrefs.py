from ref_inventory import get
from concurrent.futures import ThreadPoolExecutor
URLS={'wmt23':'https://aclanthology.org/2023.wmt-1.51.pdf','wmt24':'https://aclanthology.org/2024.wmt-1.2.pdf',
      'trybula':'https://bibliotekanauki.pl/articles/742428.pdf'}
for sid in ('2611.28252','2602.17894','2608.26638','2403.03208','2511.08991','2605.08429','2610.34681','2104.14478'):
    URLS[sid]='https://arxiv.org/pdf/'+sid
if __name__=='__main__':
    with ThreadPoolExecutor(3) as ex:list(ex.map(get,URLS.items()))
