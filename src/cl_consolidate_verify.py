"""Round trips, selector and exact ordinary/replay shortcut with no trainer."""
from cl_consolidate_score import *
def verify(s):
    for k in ('warm','literal'):
        gold=references(s,k)
        q=tests(s)
        for x in assess(s,k,gold):
            assert all(x[v]for v in ('D','A','replay','E','F','R','J','both_assignments','all7'))
        no_record=[]
        for p in q:
            v=records()[p['i']]['values']
            archive=parse(p['text'])[1]=='archive'
            no_record.append(v[0 if (archive or k=='warm')else 1])
        scores=means(s,k,no_record)
        for name,stats in scores.items():
            if 'resolver'in name:assert stats['J']==1
            else:
                assert stats['D']==stats['A']==1 and stats['F']==stats['J']==stats['E']==0
                assert stats['R']==stats['replay']==stats['basic_fail']==(k=='literal')
        print(s,k,scores['familiar_direct'])
    blank={subject_q(x):x['values'][:2]for x in records().values()}
    for arm in ('literal','swap','few','corpus','fixed','order','remove','rollback'):
        rows=stream(s,arm)
        wrong=Counter()
        for query,answer in rows:
            question,mode,board,_=parse(query)
            base=blank[question][int(mode=='current')]
            wrong['skip']+=int(base!=answer)
            wrong['use']+=int(resolver(query,blank[question][1],blank[question][0])!=answer)
        print(s,arm,wrong)
        assert wrong['skip']=={'swap':4096,'few':512,'corpus':4096,'rollback':4096}.get(arm,0)
        assert wrong['use']==(4096 if arm=='fixed'else 0)
if __name__=='__main__':
    for s in SEEDS:verify(s)
    print('verified')
