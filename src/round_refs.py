"""Methods closest to the comparison of rounds. Only publicly available research."""
from ref_inventory import get
from concurrent.futures import ThreadPoolExecutor
URLS={'thompson':'https://www.asasrms.org/Proceedings/papers/1987_139.pdf',
      'rounds':'https://www.cambridge.org/core/services/aop-cambridge-core/content/view/3633856556AFDE5A9942452F04CC5D39/S2050509425101011a.pdf/on-the-power-of-adaption-and-randomization.pdf',
      'optimall':'https://www.jstatsoft.org/article/download/v114i10/4739',
      'antos':'https://sites.ualberta.ca/~szepesva/papers/Allocation-TCS09.pdf',
      'koolen':'https://jschmidthieber.personalweb.utwente.nl/publications/JSH_Koolen23.pdf'}
for sid in '2507.16945 2604.24652 2606.08418 2606.14690 1507.04523 2512.08513'.split():
    URLS[sid]='https://arxiv.org/pdf/'+sid
if __name__=='__main__':
    with ThreadPoolExecutor(3) as ex:list(ex.map(get,URLS.items()))
