"""Public approved-only records for one repetition and submission propensity."""
from board428 import HERE,ROOT,REPS,RATES,files,menu_path,get,read,write,sha
def label(m,a,r,q):
    assert r in REPS and q in RATES and m in ('1','7')and a in ('h','m')
    return f'{m}_{a}_{r}_{q}'
def pub(m,a,r,q):
    return HERE/'releases'/(label(m,a,r,q)+'.json')
def approved(m,a,r,q,v):
    p=pub(m,a,r,q);y=read(p)
    assert set(y)=={'wins','public','tag'}and y['public']==sha(menu_path(m,a))and y['tag']==label(m,a,r,q)
    assert set(y['wins'])<=set(v['train'])and set(y['wins'].values())<={'A','B'}
    return y['wins']

