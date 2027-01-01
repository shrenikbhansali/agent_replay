from pathlib import Path
from subprocess import check_output,run
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
def build(out):
    q=(HERE/'QUESTION.md').read_bytes()
    e=HERE.parent/'editorial-v10'
    preview=e/'preview.pdf'
    raw=check_output(['pdftotext','-raw',str(ROOT/'paper/ranking-proof/paper.pdf'),'-'])
    request=b'\n\n'.join([q,b'## Proposed excerpts, source',(e/'preview.tex').read_bytes(),b'## Previous paper',raw,
                      b'## Additional proof',(HERE.parent/'practical-v9/note.tex').read_bytes(),
                      (e/'EVIDENCE.md').read_bytes(),(e/'partial.md').read_bytes(),q])
    assert all(s not in request.lower() for s in (b'sbhansali',b'shrenik',b'/storage/ice1',b'agent_replay'))
    (out/'REQUEST.md').write_bytes(request)
    for k in [1,2]:
        run(['pdftoppm','-f',str(k),'-l',str(k),'-jpeg','-jpegopt','quality=88','-scale-to','1450','-singlefile',str(preview),str(out/f'p-{k:02d}')],check=True)
if __name__=='__main__':build(Path(sys.argv[1]))
