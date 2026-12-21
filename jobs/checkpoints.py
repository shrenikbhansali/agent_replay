"""Eight tasks combined for throughput. Separate processes, identical formats."""
from replicate_routes import submit
import sys
from pathlib import Path
def work(name,order):
    assert Path('env/'+name+'.json').exists()
    big=name.startswith('olmo7')
    return ('h200' if big else 'h100','ed-qa-'+name+'-'+order,'00:55:00' if big else '00:35:00',['src/qa_eval.py',name,order])

if __name__=='__main__':
    group=sys.argv[1]
    names={'pilot': ['olmo1s'], 'small':['olmo1d','olmo1','olmo1s'],'big':['olmo7s','olmo7d','olmo7']}[group]
    tasks=[work(n,o) for o in ('native','shuffle') for n in names if ((n=='olmo1s' and o=='native')==(group=='pilot'))]
    submit('qa_'+group,tasks,[None if p=='free' else p for p in sys.argv[2:]])
