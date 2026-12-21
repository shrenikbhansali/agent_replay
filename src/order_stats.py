"""Summary of order exposure and held-out wording, with answer/order identity checks."""
from stats_io import *
from route_stats import eval_data,runs
import routes as r


def collect():
    rows=[];costs=[]
    counts={}
    for done in sorted(RUNS.glob('order_*/complete.json')):
        p=done.parent
        a=load(p/'args.json')
        k={j:a[j] for j in ('dataset','model','seed','mode')}
        source=next(d for d in runs() if d.name.startswith(f"route_{a['dataset']}_{a['model']}_{a['seed']}_observed_"))
        meta=load(p/'data.json')
        assert meta['order_hash']==load(source/'trained.json')['order_hash']
        assert meta['logged_hash']==load(source/'data.json')['labels_hash']
        matrix=np.asarray(meta['D_by_reversal'])
        if a['mode']=='confounded':assert np.diag(matrix).sum()==0
        counts.setdefault((a['model'],a['dataset'],a['seed']),set()).add(tuple(matrix.sum(0)))
        log,y,z,role=eval_data(a['dataset'])
        with np.load(p/'pred.npz') as pred:
            for style in pred.files:
                m=r.score(pred[style],y,role)
                rows.append(dict(**k,style=style,**m,path=str(p.relative_to(ROOT))))
        metrics=load(done)
        costs.append(dict(**k,path=str(p.relative_to(ROOT)),**metrics['counts'],
              train_s=metrics['train_s'],elapsed_s=metrics['elapsed'],peak=metrics['peak'],
              nlabels=meta['nlabels'],original_D0=matrix[0,0],original_D1=matrix[1,0],
              reversed_D0=matrix[0,1],reversed_D1=matrix[1,1]))
    for v in counts.values():assert len(v)==1
    write('order.csv',rows)
    write('order_cost.csv',costs)
    cols=['S','E','F','R','both','review','unchanged_live']
    report=means(rows,['dataset','model','mode','style'],cols)
    print('dataset mode style n',*cols)
    for x in report:print(x['dataset'],x['mode'],x['style'],x['n'],*[round(x[k]*100,1) for k in cols])
    return rows

if __name__=='__main__':collect()
