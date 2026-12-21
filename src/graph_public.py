"""Public graph requests. Every name and every ordered pair on the candidate menu, without the required subset."""
from graph_split import part,defs,AREAS,sha,read,source,ROOT
from functools import lru_cache
SPLITS=('stream','dev')
AREACODES={'m':'multimedia','h':'huggingface'}
def paths(area,splits=SPLITS):
    return [source(area,'tool_desc.json')]+[part(area,s,'tasks')for s in splits]
def load(area,splits=SPLITS):
    assert area in AREAS
    cases={(s,u):x for s in splits for u,x in read(part(area,s,'tasks')).items()}
    assert all(len(x['menu'])==x['n']+4 for x in cases.values())
    return cases
@lru_cache(maxsize=8)
def captions(area):
    spec=defs(area)
    return {k:k+' ('+','.join(x['inputs'])+' to '+','.join(x['outputs'])+'). '+x['desc'] for k,x in spec.items()}
def nodequestion(q,caption):
    return ('A plan should use exactly the tools needed for a request. Is the following tool needed? '
            'Answer yes or no.\nRequest: '+q+'\nTool: '+caption+'\nAnswer:')
def edgequestion(q,first,second):
    return ('In a plan to fulfill this request, should the output of tool A be used directly as an input to tool B? '
            'Answer yes or no. The direction matters.\nRequest: '+q+'\nTool A: '+first+'\nTool B: '+second+'\nAnswer:')
def text(area,x,i,j):
    a=captions(area);m=x['menu']
    if i==j:return nodequestion(x['q'],a[m[i]])
    return edgequestion(x['q'],a[m[i]],a[m[j]])
def queries(area,x):
    n=len(x['menu'])
    return [text(area,x,i,j)for i in range(n)for j in range(n)]
def cases_ids(area,shard,total,splits=SPLITS):
    return list(load(area,splits))[shard::total]
