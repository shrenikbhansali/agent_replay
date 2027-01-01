"""Build the two comparison requests without including any prior feedback."""
from hashlib import sha256
from pathlib import Path
from subprocess import run, check_output
import json,os,sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
def digest(b): return sha256(b).hexdigest()
def build(dest):
    os.umask(0o077)
    dest.mkdir(parents=True)
    old=json.loads((HERE.parent/'history/inputs.json').read_bytes())['sources']
    docs={(k if k in 'ABXC' else 'V'+str('DEFGHI'.index(k)+1)):v['path'] for k,v in old.items()}
    for i,s in enumerate(['edited','v6-theory','proof'],7):
        docs[f'V{i}']=f'paper/ranking-{s}/paper.pdf'
    sources={}
    requests={}
    content={}
    def include(key,path,pages):
        pdf=ROOT/path
        raw=check_output(['pdftotext','-raw','-enc','UTF-8',str(pdf),'-'])
        parts=raw.decode().split('\f')
        assert not parts.pop().strip() and all(p.strip() for p in parts)
        h=digest(pdf.read_bytes())
        if key.startswith('V'):
            assert h in (HERE.parent/('draft-'+key.lower())/'VERSION.md').read_text()
        elif key!='Note':
            assert h==old[key]['pdf']
        images=[]
        for i in range(1,pages+1):
            name=dest/f'{key}-{i}'
            run(['pdftoppm','-jpeg','-jpegopt','quality=85','-singlefile','-scale-to','1320','-f',str(i),'-l',str(i),str(pdf),str(name)],check=True)
            images.append(digest(name.with_suffix('.jpg').read_bytes()))
        sources[key]=dict(path=path,pdf=h,pages=len(parts),text=digest(raw),images=images)
        content[key]='\n'.join(f'[{key} page {i}]\n{p.strip()}' for i,p in enumerate(parts,1))
    for key,path in docs.items(): include(key,path,1)
    include('Note','reviews/rank2/practical-v9/note.pdf',2)
    for provider,order in [('claude',list(reversed(docs))),('codex',list(docs))]:
        d=dest/f'history-{provider}'
        d.mkdir()
        (d/'ROLE.md').write_bytes((HERE/'ROLE.md').read_bytes())
        q=(HERE/'QUESTION.md').read_text()
        msg=q+'\nFirst-page images and complete papers in order '+', '.join(order)+', followed by both images of the note.\n'
        for i,key in enumerate(order+['Note'],1):
            os.link(dest/f'{key}-1.jpg',d/f'p-{i:02d}.jpg')
            msg+=f'\n### {key}\n'+content[key]+f'\n### End {key}\n'
        os.link(dest/'Note-2.jpg',d/'p-15.jpg')
        msg+='\n'+(HERE/'EVIDENCE.md').read_text()+'\n## Decision requested\n\n'+q
        assert all(t not in msg.lower() for t in ['sbhansali','shrenik','/storage/ice1','research-acl-ranking','agent_replay'])
        assert msg.strip()+'\n'==msg
        (d/'REQUEST.md').write_text(msg)
        requests[provider]=dict(order=order,request=digest(msg.encode()),bytes=len(msg.encode()))
    info=dict(sources=sources,requests=requests)
    (dest/'inputs.json').write_text(json.dumps(info,indent=2)+'\n')
    print(sum(v['pages'] for v in sources.values()),'pages including note',requests)
if __name__=='__main__': build(Path(sys.argv[1]))
