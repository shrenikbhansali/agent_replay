"""Check archived versions and reconstruct all three editorial requests offline."""
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
from importlib.util import module_from_spec,spec_from_file_location
import json,re,sys,subprocess
import packet,short
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'history'))
from check import digest,check

def read(path):return json.loads(path.read_bytes())
def hashtext(body):return sha256(body).hexdigest()
def verify():
    assert __debug__
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)/'test'
        packet.build(dest)
        short.prepare(dest)
        assert read(dest/'inputs.json')==read(HERE/'inputs.json')
        for who in ['claude','codex']:
            d=dest/('history-'+who)
            images=[digest(p) for p in sorted(d.glob('p-*.jpg'))]
            assert len(images)==15
            if who=='claude':
                check(HERE,who,10,d/'ROLE.md',digest(d/'REQUEST.md'),images)
                continue
            old=read(HERE/'codex-10.json')
            m=read(HERE/'codex-11.json')
            assert old['exit']==1 and old['request_sha256']==read(dest/'inputs.json')['requests']['codex']['request']
            assert m['effort']=='high' and m['model']=='gpt-6.3-astra'
            assert m['request_sha256']==m['stdin_sha256']==digest(d/'REQUEST.md')
            assert m['images_sha256']==images and m['role_sha256']==hashtext((d/'ROLE.md').read_bytes().strip())
            assert m['exit']==0 and m['error']=='OSError'
            recovery=read(HERE/'recovery.json')
            assert recovery['review_sha256']==digest(HERE/'codex.md')
            assert recovery['words']==len((HERE/'codex.md').read_text().split())
            raw=HERE.parents[2]/'.bench/rank2/logs/history-codex-codex-11.stdout'
            if raw.exists():
                assert digest(raw)==recovery['stdout_sha256']
                events=[json.loads(line) for line in raw.read_text().splitlines()]
                assert [ev['type'] for ev in events]==['thread.started','turn.started','item.completed','turn.completed']
                item=events[2]['item']
                assert item['type']=='agent_message' and item['phase']=='final_answer'
                assert item['text'].strip()+'\n'==(HERE/'codex.md').read_text()
                assert events[-1]['usage']==recovery['usage']
                print('Codex answer matches completed CLI event.')
            else:print('Private CLI log absent. Verified archived response digest only.')
    second=HERE/'second'
    spec=spec_from_file_location('second_packet',second/'packet.py')
    mod=module_from_spec(spec)
    spec.loader.exec_module(mod)
    check(second,'claude',3,second/'ROLE.md',hashtext(mod.brief()),[])
    sent=read(second/'claude-1.json')
    assert sent['request_sha256']==hashtext(mod.build())
    answer=read(second/'claude-2.json')
    assert sent['state']=='sent' and all(sent[k]==answer[k] for k in ['model','effort','stdin_sha256','role_sha256','request_sha256','images_sha256'])
    assert digest(HERE/'sixteen.pdf')=='7956845d26de3cbebca22aeb365eaa875b794de744a017b8fe7f9c7119099d24'
    table=subprocess.check_output([sys.executable,'-B',str(HERE/'prefix.py')])
    assert (HERE/'partial.md').read_bytes().endswith(table)
    for href in re.findall(r'\]\(([^)]+)\)',(HERE/'README.md').read_text()+(HERE/'provenance.md').read_text()):
        assert (HERE/href.split('#')[0]).is_file(),href
    print('Verified three consultations, evidence, links and panel breakdown.')
if __name__=='__main__':verify()
