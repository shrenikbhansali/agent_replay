"""Recover a missing sbatch acknowledgment using Slurm's stored submission line.

Invoke for a specific job after a socket timeout. Does not retry the original job.
Optionally submit the missing verifier and remaining rows once the ID is recorded.
"""
import argparse,fcntl,json,shlex,subprocess,os,hashlib
import checkin1 as c
def recover(tag,job,finish):
    if not job.isdecimal() or not tag.isalnum():raise ValueError('Invalid job or batch')
    path=c.LOGS/tag/'receipts.jsonl'
    with (c.LOGS/'.submit.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        rows=[json.loads(x)for x in path.read_text().splitlines()]
        header=rows[0];batch=header['manifest']
        assert header['tag']==tag and batch==json.loads((c.ROOT/'jobs'/(tag+'.json')).read_bytes())
        assert all(hashlib.sha256((c.ROOT/f).read_bytes()).hexdigest()==h for f,h in header['files'].items())
        assert 'request'in rows[-1]and len(rows)%2==0
        index=(len(rows)-2)//4;verify=len(rows)%4==0
        argv=rows[-1]['request']
        assert job not in [x.get('accepted')for x in rows]
        query=['sacct','-nXP','-j',job,'-o','jobid,user,jobname,state,submitline']
        output=subprocess.check_output(query,text=True).strip().splitlines()
        assert len(output)==1,output
        jid,user,label,state,line=output[0].split('|',4)
        assert jid==job and user==os.environ['USER']and '--job-name='+label in argv
        assert shlex.split(line)==argv,(line,argv)
        exclusion=next((a[10:]for a in rows[1]['request']if a.startswith('--exclude=')),None)
        assert argv==c.command(tag,batch[index],rows[-2]['accepted']if verify else None,
                               exclude=exclusion)
        rest=len(batch)-index-1
        if finish:
            active=c.live()
            assert state in ('RUNNING','PENDING','COMPLETED','CONFIGURING')
            assert len(active)+2*rest+int(not verify)<=50
            assert sum('gpu'in p or 'gpu'in g for _,_,_,p,g in active)+rest<=25
            taken={j for _,j,*_ in active}
            assert all(f'ci1-{tag}-{row[0]}' + suf not in taken
                       for row in batch[index+1:]for suf in ('','-v'))
            if not verify:assert label+'-v'not in taken
        with path.open('a')as f:
            c.append(f,accepted=jid,reconciled=dict(source=query,state=state,submitline=line))
            print('Reconciled',jid,label,state,flush=True)
            if not finish:return
            if not verify:c.send(f,c.command(tag,batch[index],job))
            for row in batch[index+1:]:
                fit=c.send(f,c.command(tag,row,exclude=exclusion))
                c.send(f,c.command(tag,row,fit))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag');parser.add_argument('job');parser.add_argument('--finish',action='store_true')
    args=parser.parse_args();recover(args.tag,args.job,args.finish)
