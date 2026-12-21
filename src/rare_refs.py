"""Public metadata for the second private draft. No user content uploaded."""
import ref_meta as rm
from pathlib import Path

DOIS=dict(pathak='10.1214/aos/1176343601',cohen='10.14778/1453856.1453884',kremers='10.1080/01621459.1986.10478375',
          gy='10.1002/sim.6006',devroye='10.1214/16-aos1440',hahn='10.2147/clep.s573511')
ACL=dict(multi='2023.findings-acl.48',slurp='2020.emnlp-main.588')
ARX=dict(massive='2204.08582',ch='1702.05678',zhao='2309.08808',pay='2609.17560',wuq='2601.20251',
         dixon='2505.09828',corun='2608.14376',llm42='2601.17768',signal='2608.13607',
         smol='2502.02737',benefit='2604.24652',cs='2006.04347')
rm.DOI.update(DOIS);rm.ACL.update(ACL);rm.ARX.update(ARX)
if __name__=='__main__':
    with rm.concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(rm.fetch,[*DOIS,*ACL,*ARX]))
    for key in DOIS:
        path=rm.BASE/f'{key}.json'
        if path.exists():
            v=rm.load(path)
            print(key,v.get('title'),v.get('page'),v.get('author',[{}])[0])
    for key in ARX:
        path=rm.BASE/f'{key}.bib'
        if path.exists():
            print(key,next(l.strip() for l in path.read_text().splitlines() if 'title' in l))

