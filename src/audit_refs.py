from ref_inventory import get
from concurrent.futures import ThreadPoolExecutor
URLS={'maximin':'https://www3.stat.sinica.edu.tw/ss_newpaper/SS-2024-0359_na.pdf',
      'regression':'https://aclanthology.org/2021.acl-long.515.pdf',
      'order':'https://aclanthology.org/2024.findings-naacl.130.pdf',
      'muscle':'https://aclanthology.org/2024.findings-emnlp.430.pdf',
      'gps':'https://aclanthology.org/2026.findings-emnlp.1290.pdf',
      'statmatch':'https://www.scb.se/contentassets/ca21efb41fee47d293bbee5bf7be7fb3/uncertainty-analysis-in-statistical-matching.pdf'}
for sid in ('2610.20993','2608.10113','2306.13697'):
    URLS[sid]='https://arxiv.org/pdf/'+sid
if __name__=='__main__':
    with ThreadPoolExecutor(3) as ex:list(ex.map(get,URLS.items()))
