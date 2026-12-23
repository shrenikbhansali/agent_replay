"""Small WebShop checkout arrays with explicit CPU dependencies and an aggregate report."""
import argparse,json,subprocess,os
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def schedule(label,sources,verify,evidence=False):
    assert label.isalnum()and len(sources)==len(verify)>=2 and all(x.isdigit()for x in sources+verify)
    path=root/'logs'/('ax-order-'+label+'.jsonl')
    assert not path.exists()
    live=subprocess.check_output(['squeue','-h','-r','-u',os.environ['USER'],'-o','%i'],text=True)
    if len(live.splitlines())+7>50:raise SystemExit('Insufficient queue space for seven CPU jobs')
    code='src/evidence1162.py'if evidence else'src/checkout1159.py'
    def submit(i,depends,tail):
        args=['sbatch','--parsable','--job-name=axorder'+label+str(i),'--time=30','--dependency=afterok:'+':'.join(depends),
              '--kill-on-invalid-dep=yes','jobs/torchbig.sh',code,*tail]
        print(json.dumps(dict(request=args)),file=f,flush=True)
        job=subprocess.check_output(args,text=True).strip()
        assert job.isdigit()
        print(json.dumps(dict(job=job)),file=f,flush=True)
        print(label,i,job)
        return job
    with path.open('x')as f:
        jobs=[submit(i,verify,(['buy']if evidence else [])+[str(i),str(i+64),*sources])for i in range(0,384,64)]
        submit('r',jobs,['report',*jobs])
if __name__=='__main__':
    os.chdir(root);os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--sources',nargs='+',required=True)
    parser.add_argument('--checks',nargs='+',required=True)
    parser.add_argument('--evidence',action='store_true')
    args=parser.parse_args()
    schedule(args.name,args.sources,args.checks,args.evidence)
