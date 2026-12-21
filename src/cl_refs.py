"""Local copies for the direct continual learning study. Retain full-text versions and hashes."""
from ref_inventory import get
from concurrent.futures import ThreadPoolExecutor
import sys
URLS={"programmem":"https://aclanthology.org/2026.findings-emnlp.1048.pdf",
      "forgetforget":"https://openreview.net/pdf?id=fvL8IIEPxG",
      "factoids":"https://openreview.net/pdf?id=5Yd5QAKIFR"}
ids='2310.14152 2605.12752 2608.19013 2608.05446 2609.04280 2607.26598 2610.15677 2605.09608 2607.11020'.split()
if len(sys.argv)>1:ids=sys.argv[1:];URLS={}
for sid in ids: URLS[sid]='https://arxiv.org/pdf/'+sid
if __name__=='__main__':
    with ThreadPoolExecutor(3) as ex:list(ex.map(get,URLS.items()))

