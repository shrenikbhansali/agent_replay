"""Check all coverage states, selectors and bar endpoints in offline Chrome at two widths."""
from pathlib import Path
import os,subprocess,tempfile,shutil,hashlib,sys
root=Path(__file__).resolve().parents[1]
page=root/'directions/assisted-practice/results/explore.html'
test="""<script>
function test(){
 const assert=x=>{if(!x)throw new Error('check failed')};
 let seen=0;
 for(const section of Array.from(el('panel').options).map(o=>o.value)){
  el('panel').value=section;setPanel();
  const source=section==='stream'?D.stream:D.observations;
  const panel=section==='clean'?'clean':'metrics';
  const expectedModels=new Set(source.map(x=>x.m));
  assert(expectedModels.size===models.options.length);
  for(const m of expectedModels){
  models.value=m;reset();
  for(const s of Array.from(seed.options).map(o=>o.value)){
   seed.value=s;
   for(const mode of (section==='stream'?['free']:['free','legal','guard']))for(const metric of ['10','15','30','50','cost']){
    el('mode').value=mode;el('metric').value=metric;draw();
    assert(document.documentElement.scrollWidth<=window.innerWidth+1);
    const all=source.filter(x=>x.m===m&&x.seed===s&&x.mode===mode&&['cue','none'].includes(x.support));
    const displayed=Array.from(document.querySelectorAll('.vals span')).map(x=>x.textContent).filter(x=>x!=='—');
    assert(displayed.length===all.length);
    for(const x of all){
     const row=Array.from(document.querySelectorAll('.row')).find(y=>y.querySelector('.name').textContent===D.arms[x.arm]);
     const k=x.support==='none'?0:1;
     const expected=metric==='cost'?x[panel].cost.toFixed(1):String(x[panel].wins[metric]);
     assert(row.querySelectorAll('.vals span')[k].textContent===expected);
     const raw=metric==='cost'?x[panel].cost:x[panel].wins[metric];
     const width=100*raw/(metric==='cost'?50:x[panel].n);
     assert(Math.abs(parseFloat(row.querySelectorAll('.bar')[k].style.width)-width)<.001);
     assert(el('receipts').textContent.includes(x.job));seen++;
    }
   }
  }
  }
 }
 assert(seen===10*D.observations.filter(x=>['cue','none'].includes(x.support)).length+5*D.stream.length);
 document.body.dataset.test='passed';
}
test();
</script>"""
if __name__=='__main__':
    contents=page.read_text()
    print('page',hashlib.sha256(contents.encode()).hexdigest())
    for width in (390,1200):
        with tempfile.TemporaryDirectory()as d:
            target=Path(d)/'test.html';target.write_text(contents.replace('</body>',test+'</body>'))
            cmd=[shutil.which('google-chrome'),'--headless','--no-first-run','--no-default-browser-check','--disable-background-networking',
                '--disable-sync','--disable-component-update','--disable-default-apps','--disable-extensions','--host-resolver-rules=MAP * ~NOTFOUND',
                '--disable-gpu','--disable-dev-shm-usage','--user-data-dir='+d+'/profile','--window-size='+str(width)+',940','--dump-dom',target.as_uri()]
            x=subprocess.run(cmd,env=dict(os.environ,HOME=d,XDG_CONFIG_HOME=d,XDG_CACHE_HOME=d),capture_output=True,timeout=120)
            if x.returncode or b'data-test="passed"' not in x.stdout:
                print(x.stderr.decode(errors='replace')[-840:]);sys.exit(1)
            print('passed',width)
