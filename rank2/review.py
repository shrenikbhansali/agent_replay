"""One explicit isolated reviewer invocation per process. Preserve exact prompts separately."""
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from datetime import datetime, timezone
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'reviews/v4'))
from review_cli import arguments, claude_result
def digest(x): return hashlib.sha256(x).hexdigest()
def run(folder,provider,attempt):
    folder=folder.resolve()
    model={'codex':'gpt-6.3-astra','claude':'claude-opus-5-5'}[provider]
    role=(folder/'ROLE.md').read_text().strip()
    text=(folder/'REQUEST.md').read_text().strip()+'\n'
    private=root/'.bench/rank2/logs'
    result=folder/(provider+'.md')
    meta=folder/f'{provider}-{attempt}.json'
    if meta.exists() or result.exists(): raise FileExistsError(meta)
    stamp=lambda: datetime.now(timezone.utc).isoformat(timespec='seconds')
    cli=shutil.which('codex') if provider=='codex' else str(root.parent/'research-acl-v4/.bench/oral/review4/tools/claude')
    with tempfile.TemporaryDirectory(prefix='rank2-review-') as tmp:
        dest=Path(tmp)
        images=[shutil.copyfile(p,dest/p.name) for p in sorted(folder.glob('p-*.jpg'))]
        (dest/'request.txt').write_text(text)
        call,data=arguments(provider,cli,model,dest,(role,text,images))
        call=[s.replace('model_reasoning_effort="xhigh"','model_reasoning_effort="high"') for s in call]
        long_comparison = folder.name == 'history-' + provider
        if long_comparison and provider == 'codex':
            call[2:2] = ['-c','model_context_window=872000']
        manifest=dict(model=model,effort='high',start=stamp(),provider=provider,
                      role_sha256=digest(role.encode()),request_sha256=digest(text.encode()),
                      stdin_sha256=digest(data.encode()),images_sha256=[digest(x.read_bytes()) for x in images],
                      state='sent',cli_version=subprocess.check_output([cli,'--version'],text=True).strip())
        if long_comparison and provider == 'codex':
            manifest['model_context_window']=872000
        with meta.open('x') as fp: json.dump(manifest,fp,indent=2)
        try:
            p=subprocess.run(call,input=data.encode(),capture_output=True,timeout=1200,cwd=dest)
            log=private/(folder.name+'-'+provider+'-'+str(attempt))
            log.with_suffix('.stdout').write_bytes(p.stdout)
            log.with_suffix('.stderr').write_bytes(p.stderr)
            manifest['exit']=p.returncode
            if p.returncode: raise RuntimeError('CLI returned nonzero')
            if provider=='claude':
                r=claude_result(p.stdout,model)
                if r.get('is_error',True) or r.get('subtype')!='success': raise RuntimeError('Claude response unavailable')
                review=r['result']
            else:
                for line in p.stdout.splitlines():
                    event=json.loads(line)
                    if event.get('item',{}).get('type') in ['command_execution','mcp_tool_call','web_search']:
                        raise RuntimeError('Reviewer used tools')
                review=(dest/'answer.md').read_text()
            if not review.strip(): raise RuntimeError('Empty response')
            with result.open('x') as fp: fp.write(review.strip()+'\n')
            manifest.update(state='received',review_sha256=digest(result.read_bytes()),words=len(review.split()))
        except Exception as e:
            manifest.update(state='failed',error=type(e).__name__)
            raise
        finally:
            manifest['end']=stamp()
            meta.write_text(json.dumps(manifest,indent=2)+'\n')
            print(manifest)
if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('provider',choices=['codex','claude'])
    p.add_argument('attempt',type=int)
    run(**vars(p.parse_args()))
