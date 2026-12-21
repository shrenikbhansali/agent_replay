from ref_inventory import get
from concurrent.futures import ThreadPoolExecutor
URLS={'partial_monitoring':'https://www.jmlr.org/papers/volume24/22-1248/22-1248.pdf',
      'active_ranking':'https://papers.nips.cc/paper/4495-active-comparison-of-prediction-models.pdf',
      'active_testing':'https://proceedings.mlr.press/v139/kossen21a/kossen21a.pdf',
      'partial_id':'https://papers.neurips.cc/paper_files/paper/2024/file/f4c6bec746b0aeca8c2cd15096f1ad1f-Paper-Conference.pdf',
      'partial_label':'https://jmlr.org/papers/volume12/cour11a/cour11a.pdf',
      'goemotions':'https://aclanthology.org/2020.acl-main.372.pdf'}
for sid in ('2409.05729','2411.03195','2611.31900','2406.08673','2410.01257','2203.00194','2103.05331'):
    URLS[sid]='https://arxiv.org/pdf/'+sid
if __name__=='__main__':
    with ThreadPoolExecutor(3) as ex:list(ex.map(get,URLS.items()))
