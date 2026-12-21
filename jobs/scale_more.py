from replicate_routes import submit
import sys
if __name__=='__main__':
    tasks=[]
    for seed in (23,47):
        for arm in ('confounded','crossed','observed'):
            for dataset in ('bank','clinc'):
                for model in ('olmo7','smol17'):
                    gpu,tm=('h200','00:45:00') if model=='olmo7' else ('h100','00:20:00')
                    src='src/route_train.py' if arm=='observed' else 'src/order_train.py'
                    tasks.append((gpu,f'ed-sm-{model}-{dataset}-{arm}-{seed}',tm,[src,model,dataset,str(seed),arm]))
    parents=sys.argv[1:]
    assert len(parents)==7
    submit('scale_more',tasks,parents)
