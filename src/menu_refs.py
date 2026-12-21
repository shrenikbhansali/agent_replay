from ref_inventory import get
from concurrent.futures import ThreadPoolExecutor
URLS={'active_model':'https://link.springer.com/content/pdf/10.1007/s10994-024-06603-1.pdf',
      'stratified':'https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/12117.pdf',
      'optwts':'https://artowen.su.domains/reports/optwtsmis.pdf',
      'adaptive_graphs':'https://www.asasrms.org/Proceedings/papers/1998_003.pdf',
      'wmt_sxs':'https://aclanthology.org/2025.acl-long.1002.pdf'}
for sid in ('2306.13471','2401.14100','2607.08347','1805.00829'):
    URLS[sid]='https://arxiv.org/pdf/'+sid
if __name__=='__main__':
    with ThreadPoolExecutor(3) as ex:list(ex.map(get,URLS.items()))
