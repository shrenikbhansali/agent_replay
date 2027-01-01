"""Assemble a fresh adjudication request with no previous reviews or scores."""
from pathlib import Path
from subprocess import check_output
import sys
HERE=Path(__file__).resolve().parent
ED=HERE.parent
ROOT=ED.parents[2]
def build():
    q=(HERE/'QUESTION.md').read_bytes()
    return b'\n\n'.join([q,b'## Base paper',check_output(['pdftotext','-raw',str(ROOT/'paper/ranking-proof/paper.pdf'),'-']),
        b'## Two-page note in TeX',(ED.parent/'practical-v9/note.tex').read_bytes(),
        (ED/'EVIDENCE.md').read_bytes(), (ED/'partial.md').read_bytes(),
        b'## Additional descriptive check. Losses in percentage points among misses when always choosing the unique printed F2 leader. The F2 leader need not be the benchmark pair leader.',
        check_output([sys.executable,'-B',str(ED/'losses.py')]),q])
if __name__=='__main__':
    output=Path(sys.argv[1])
    output.mkdir(mode=0o700,parents=True)
    request=build()
    assert all(s not in request.lower() for s in (b'sbhansali',b'shrenik',b'/storage/ice1',b'agent_replay'))
    (output/'ROLE.md').write_bytes((HERE/'ROLE.md').read_bytes())
    (output/'REQUEST.md').write_bytes(request)

def brief():
    raw=check_output(['pdftotext','-raw','-f','1','-l','8',str(ROOT/'paper/ranking-proof/paper.pdf'),'-'])
    q=(HERE/'BRIEF.md').read_bytes()
    return b'\n\n'.join([q,b'## V9 main pages',raw,b'## New note in TeX',(ED.parent/'practical-v9/note.tex').read_bytes(),(ED/'EVIDENCE.md').read_bytes(),(ED/'partial.md').read_bytes(),q])
