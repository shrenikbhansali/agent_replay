"""Independent count plus direct exercise of a pinned public selector on training data.
The Dataset stand-in supports only the order-preserving operations used in this function.
No external calls, no dev or test files, no model training.
"""
from trace499 import ROOT,hx,sha,norm,put,os,json,Path,collections
import ast,random,sys,io,contextlib
from collections import Counter
BASE=ROOT/'external/cl-code/WoodScene--FOREVER'
SRC=BASE/'data_superni'
OUT=ROOT/'results/program/501'
def fn(f,h,method,env):
    p=BASE/'utils'/f
    assert sha(p)==h
    [node]=[x for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef)and x.name==method]
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),env)
    return env[method]
order=fn('dataset_order.py','b9a5ec55c7195b846a9b67bdbd4724ab6a53cca85a81cbde2c3439dc636d21d4','get_dataset_order',{})
class Table:
    def __init__(self,rows):
        self.rows=rows
        self.labels=[x['output']for x in rows]
    def __len__(self):return len(self.rows)
    def __getitem__(self,k):
        assert k=='output'
        return self.labels
    def select(self,inds):
        assert len(set(inds))==len(inds)
        return Table([self.rows[j]for j in inds])
def data(t):
    assert t in order(7)
    return SRC/'train'/f'{t}.json'
def read(t):
    rows=json.loads(data(t).read_text())
    assert all(isinstance(x['output'],str)and isinstance(x['input'],str)and isinstance(x['instruction'],str)for x in rows)
    return rows
def mocked(name,data_files,cache_dir):
    t=Path(data_files).stem
    assert name=='json'and Path(data_files)==data(t)
    return dict(train=Table([dict(x,task=t)for x in read(t)]))
def concat(blocks):return Table([x for b in blocks for x in b.rows])
def audit():
    get=fn('load_data.py','df244882f4c71455fb448adec4fdb1569028530b8bf7a09a4581c43902b0e042','load_memory_buffer',
           dict(get_dataset_order=order,Counter=Counter,os=os,random=random,load_dataset=mocked,concatenate_datasets=concat))
    assert sorted(order(7))==sorted(order(8))and len(set(order(7)))==15
    info=dict(source=sha(Path(__file__)),files={p:sha(BASE/p)for p in ('utils/load_data.py','utils/dataset_order.py',
      'src/finetune_cl_our_llama.py','src/eval_avgPerf_superni.py','scripts/run_train_cl_ours_llama.sh')},
      order={str(i):order(i)for i in range(1,9)},tasks={},stages={})
    tables=info['tasks']
    for t in sorted(order(7)):
        rows=read(t);hist=Counter(x['output']for x in rows);n=len(rows)
        b=int(n*2/100)
        s=max(1,b//len(hist))
        actual=max(b,sum(min(c,s)for c in hist.values()))
        tables[t]=dict(sha=sha(data(t)),n=n,distinct=len(hist),nominal=b,inferred=actual,
            inputs=len(set(norm(x['input'])for x in rows)),
            questions=len(set(norm(x['instruction']+' '+x['input'])for x in rows)),
            empty=sum(not x['output'].strip()for x in rows))
        print(t,n,len(hist),b,actual,tables[t]['questions'],tables[t]['empty'])
    for k in (7,8):
        prev=order(k)[:-1]
        with contextlib.redirect_stdout(io.StringIO()):
            picked=get(k,len(prev),str(SRC),2,None)
        counts=Counter(x['task']for x in picked.rows)
        assert dict(counts)=={t:tables[t]['inferred']for t in prev}
        series=[]
        for j in range(1,len(prev)+1):
            u=order(k)[:j]
            series.append(dict(prior=sum(tables[t]['n']for t in u),nominal=sum(tables[t]['nominal']for t in u),
              selected=sum(counts[t]for t in u)))
        info['stages'][str(k)]=dict(stream=series,counts=dict(counts),picked=hx([(x['task'],x['id'])for x in picked.rows]))
        print('order',k,'final',series[-1],'sum',sum(x['selected']for x in series),sum(x['nominal']for x in series))
    print('hash',put(OUT/'inventory.json',info))
if __name__=='__main__':
    os.umask(0o077)
    audit()
