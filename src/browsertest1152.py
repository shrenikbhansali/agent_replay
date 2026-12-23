"""Exercise the exported page locally with the system browser on a CPU node."""
from pathlib import Path
import os,tempfile,subprocess,shutil,sys,hashlib
HERE=Path(__file__).resolve()
ROOT=HERE.parents[1]
PAGE=ROOT/"paper/verified/reader/explore.html"
DEST=ROOT/"paper/verified/build"
TEST=r"""
<script>
function check(ok,code){if(!ok)throw new Error("reader test "+code)}
function choose(id,value){
 document.getElementById(id).selectedIndex=value;
 document.getElementById(id).dispatchEvent(new Event('change'))
}
function runAll(){
 check(document.body.dataset.ready==='yes',1)
 check(d.examples.length===200 && d.images.length===1087,2)
 check(document.querySelectorAll('#calls .map img').length===3,3)
 check($('calls').textContent.includes('Opposite region'),4)
 check($('calls').textContent.includes('Correct'),5)
 $('reject').click()
 check($('calls').textContent.includes('Rejected'),6)
 $('reset').click()
 $('forward').click()
 check(val('region')===1,7)
 $('back').click()
 check(val('region')===0,8)
 $('disagree').click()
 for(let i=0;i<7;i++){
   choose('model',i)
   for(let n=0;n<4;n++){
    choose('world',n%2)
    choose('region',199-n)
    choose('now',n>>1)
    choose('old',n%2)
    check(document.querySelectorAll('#calls article').length===3,9)
   }
 }
 $('reset').click()
 for (let i=0;i<4;i++){
   choose('axis',i)
   check(document.querySelectorAll('#graph svg g').length===229,10)
 }
 choose('step',0)
 check($('stepTitle').textContent==='Step 1 of 63',11)
 $('firstCase').click()
 check($('edits').textContent.includes('107'),12)
 choose('axis',0)
 for(let index=0;index<8;index++){
   choose('student',index)
   choose('metric',index%4)
   check(document.querySelectorAll('#joint tbody tr').length===2,13)
   choose('chat',index)
   $('penalty').value=index%6
   $('penalty').dispatchEvent(new Event('input'))
   check($('reward').textContent.length>35,14)
 }
 choose('student',0);choose('metric',0);choose('chat',0);$('equal').click();
 check($('movement').textContent.includes('36.39'),15)
 check($('reward').textContent.includes('1.98'),16)
 for(let i=0;i<3;i++){
   choose('component',i)
   check(document.querySelectorAll('#heat button').length===20,17)
   for (let j=0;j<20;j++){
    document.querySelectorAll('#heat button')[j].click();
    check(chosen===j,18)
   }
 }
 choose('component',0);document.querySelectorAll('#heat button')[0].click()
 check($('allPairs').textContent.includes('19 of 20'),19)
 for (let b of document.querySelectorAll('nav button')){
   b.click()
   check(!$(b.dataset.page).hidden,20)
   check(document.querySelectorAll("main > section:not([hidden])").length===1,21)
   check(!/NaN|undefined|Infinity/.test($(b.dataset.page).textContent),22)
   check(document.documentElement.scrollWidth<=innerWidth+1,23)
 }
 document.querySelector('[data-page="maps"]').click()
 document.body.dataset.test="ok"
}
try{runAll()}catch(e){document.body.dataset.test=String(e.stack||e).slice(0,300)}
</script>
"""
def run():
    assert __debug__
    task=sys.argv[1]
    assert task in ("check","maps","relay","state","cost","change","mobile")
    source=PAGE.read_text()
    print(hashlib.sha256(source.encode()).hexdigest(),flush=True)
    browser=shutil.which("google-chrome")
    assert browser
    output=DEST/("browser-"+task+".png")
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR","/tmp")) as name:
        t=Path(name)
        env=dict(os.environ,HOME=name,XDG_CONFIG_HOME=name,XDG_CACHE_HOME=name)
        for width,height in ([(1280,980),(389,850)] if task=="check" else [(389,920) if task=="mobile" else (1280,1030)]):
            test=TEST if task=="check" else "" if task in ("maps","mobile") else '<script>go("'+task+'")</script>'
            f=t/"check.html";f.write_text(source.replace("</html>",test+"</html>"))
            args=[browser,"--headless","--no-first-run","--no-default-browser-check","--disable-background-networking",
                 "--disable-sync","--disable-component-update","--disable-default-apps","--disable-extensions",
                 "--host-resolver-rules=MAP * ~NOTFOUND","--disable-gpu","--disable-dev-shm-usage",
                 "--user-data-dir="+str(t/("profile"+str(width))),"--window-size=%s,%s"%(width,height)]
            dest=t/"image.png"
            args+=(["--dump-dom"] if task=="check" else ["--screenshot="+str(dest)])
            x=subprocess.run(args+[f.as_uri()],capture_output=True,env=env,timeout=110)
            if x.returncode or (task=="check" and b'data-test="ok"' not in x.stdout):
                print(x.stderr.decode(errors="replace")[-1700:])
                if b"<body" in x.stdout:print(x.stdout.split(b"<body",1)[1][:520])
                raise SystemExit("browser check failed")
            if task!="check":
                assert dest.stat().st_size>10000
                shutil.copyfile(dest,output)
            print("passed",width,task,flush=True)
if __name__=="__main__":run()
