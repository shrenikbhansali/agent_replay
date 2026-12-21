"""Check the replication estimator against all existing paired STE development cells. No new requests or references."""
import sqlite3,csv,itertools,os
import held748 as rep
from held748 import ROOT,np,src
def run():
    for b in '71':
        p=ROOT/'results/program/729'/b/'X1_Y1_X2_Y2_X3_Y3_B'
        rows=[]
        def data(tag):
            with (p/(tag+'.csv')).open()as f:return list(csv.DictReader(f))
        for r in data('cases'):
            u={k:int(r[k])for k in ('joint','method','arguments','valid','declared','inputs','at','pair')}
            u.update(api=r['api'],key=r['key'],sign=int(r['assignment']),focus=1 if r['view']=='full'else -1,arm=r['policy'],
                     copy=int(r['copies']),stopped=0,outputs=int(r['tokens']),novel=int(not int(r['seen'])and not int(r['empty'])))
            for draw,kind in itertools.product('123','AO'):
                rows.append(dict(**u,draw=draw,kind=kind))
        tables=rep.reduce_rows('dev','123','AO',rows)
        old={(r['panel'],r['rep'],r['cell']):r for r in data('cells')}
        count=0
        for x in tables['effects']:
            if x['kind']=='A-O':
                assert abs(x['estimate'])<1e-13
                continue
            metric={'copy':'copies','outputs':'tokens'}.get(x['metric'],x['metric'])
            tag={'conflict':'mismatch','at_plus':'full_effect','at_minus':'blank_effect','plus_plus':'full_full',
                 'plus_minus':'full_blank','minus_plus':'blank_full','minus_minus':'blank_blank'}.get(x['contrast'],x['contrast'])
            if tag in ('match-B','conflict-B','B')or metric=='stopped':continue
            src_entry=old['all'if x['part']=='all'else'novel_nonempty',x['assignment'],tag]
            assert abs(float(src_entry[metric])-x['estimate'])<1e-8,(x,src_entry)
            count+=1
        assert count==2*2*4*4*8*9
        print('verified',b,count,flush=True)
if __name__=='__main__':os.umask(0o077);run()
