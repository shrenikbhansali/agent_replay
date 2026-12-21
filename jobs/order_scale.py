from replicate_routes import submit
import sys
if __name__=='__main__':
    tasks=[]
    for task in ('observed','confounded','crossed','partial','paired'):
        for data in ('bank','clinc'):
            for model in ('olmo7','smol17'):
                heavy=model=='olmo7'
                f='src/route_train.py' if task in ('observed','partial') else 'src/order_train.py'
                tasks.append(('h200' if heavy else 'h100',f'ed-sc-{model}-{data}-{task}',
                      '00:45:00' if heavy else '00:20:00',[f,model,data,'11',task]))
    parents=sys.argv[1:]
    submit('order_scale',tasks,parents+[None]*(6-len(parents)))
