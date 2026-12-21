from replicate_routes import submit
from pathlib import Path
import sys
if __name__=='__main__':
    tasks=[]
    for m,s in [('olmo1',11),('olmo7',11),('olmo1',23),('olmo1',47)]:
        tasks.append(('h100' if m=='olmo1' else 'h200','ed-esa-'+m+'-'+str(s),'00:30:00',['src/wmt25_eval.py',m,str(s)]))
    assert Path('external/wmt-v1/25esa/manifest.json').is_file()
    submit('wmt25_proxy',tasks,[None]*int(sys.argv[1]))
