"""Use an isolated, offline Chromium process over pipes to exercise the case browser."""
from pathlib import Path
import base64,json,os,subprocess,tempfile,time,sys,select,shutil,signal
ROOT=Path(__file__).resolve().parents[1]
def launch(page,tmp):
    ci,pi=os.pipe()
    po,co=os.pipe()
    def connect():
        os.dup2(ci,3)
        os.dup2(co,4)
    flags=['--user-data-dir='+tmp,'--remote-debugging-pipe','--headless','--no-first-run','--disable-gpu',
           '--no-default-browser-check','--disable-sync','--disable-extensions','--disable-default-apps',
           '--disable-background-networking','--disable-component-update','--disable-domain-reliability',
           '--no-pings','--disable-dev-shm-usage','--host-resolver-rules=MAP * ~NOTFOUND','about:blank']
    std=ROOT/'demo'/('chrome-'+page.stem+'.log')
    chrome=shutil.which('google-chrome')or shutil.which('chromium')
    if not chrome:raise FileNotFoundError('local Chrome or Chromium')
    if Path('/opt/google/chrome/chrome').is_file():chrome='/opt/google/chrome/chrome'
    child=subprocess.Popen([chrome,*flags],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
             stderr=std.open('w'),pass_fds=tuple(set([3,4,ci,co])),preexec_fn=connect,start_new_session=True)
    os.close(ci);os.close(co)
    data=b'';nr=0;session=None;failures=[]
    def rpc(method,**kwargs):
        nonlocal data,nr
        nr+=1
        entry=dict(method=method,params=kwargs,id=nr)
        if session:entry['sessionId']=session
        buf=json.dumps(entry).encode()+b'\x00'
        while buf:buf=buf[os.write(pi,buf):]
        while True:
            while b'\x00'not in data:
                if not select.select([po],[],[],45)[0]:raise TimeoutError(method)
                chunk=os.read(po,131072)
                if not chunk:raise RuntimeError(std.read_text()[-700:])
                data+=chunk
            msg,data=data.split(b'\x00',1)
            q=json.loads(msg)
            if q.get('method')=='Runtime.exceptionThrown':failures.append(q)
            if q.get('id')==nr:
                if 'error'in q:raise ValueError(q['error'])
                return q['result']
    def run(js):
        out=rpc('Runtime.evaluate',expression=js,returnByValue=True,awaitPromise=True)
        if 'exceptionDetails'in out:raise RuntimeError(out['exceptionDetails'])
        return out['result'].get('value')
    def capture(s):
        target=ROOT/'demo'/f'{page.stem}-{s}.png'
        target.write_bytes(base64.b64decode(rpc('Page.captureScreenshot',format='png')['data']))
    try:
        target=rpc('Target.createTarget',url='about:blank')['targetId']
        session=rpc('Target.attachToTarget',targetId=target,flatten=True)['sessionId']
        rpc('Page.enable');rpc('Runtime.enable')
        rpc('Emulation.setDeviceMetricsOverride',width=1220,height=1180,deviceScaleFactor=1,mobile=False)
        rpc('Page.navigate',url=page.resolve().as_uri())
        for _ in range(180):
            if run("document.readyState==='complete' && document.querySelectorAll('.card').length===2"):break
            if failures:raise RuntimeError(failures)
            time.sleep(.05)
        else:raise AssertionError('page did not load')
        capture('desk')
        print('initial',run("el('turn').textContent"),flush=True)
        for action,expected in [('next',1),('next',2),('reset',0),('finish',16),('reset',0),('find',0)]:
            n=run("el('"+action+"').click();complete")
            assert n==expected
        assert run("el('reveal').click();document.querySelectorAll('.advice').length")==2
        run("el('finish').click()")
        capture('end')
        checks=run("""(()=>{
          let n=0;
          for(const m of Object.values(DATA.models)){
            for(const fields of Object.values(m.sets)) for(const [t,tool]of Object.entries(fields)){
              const opts=space(t);
              for(const p of tool.people)for(const [k,runs] of Object.entries(p.runs)){
                for(let h=0;h<2;h++) for(const method of ['center','raw','popular']){
                    const trace=play(orderFor(tool,p,k,h,method),opts,tool,p.y[h]);
                    const wrong=trace.filter(a=>!a.accepted).length;
                    if(method!=='popular'&&wrong!==runs[h][method+'_errors'])throw Error('trace');
                    if(trace.length!==16||trace[15].left.length!==1)throw Error('unidentified');
                    n++;
                }
              }
            }
          }
          return n
        })()""")
        print('checked all trajectories',checks,flush=True)
        for size in (390,320,720,918,1200):
            rpc('Emulation.setDeviceMetricsOverride',width=size,height=900,deviceScaleFactor=1,mobile=False)
            run("el('model').selectedIndex=el('model').options.length-1;el('model').dispatchEvent(new Event('change'));el('reset').click();el('method').selectedIndex=2;el('method').dispatchEvent(new Event('change'));el('next').click()")
            over=run("document.documentElement.scrollWidth-document.documentElement.clientWidth")
            print('width',size,'overflow',over,flush=True)
            assert over==0
            if size==390:capture('phone')
        assert not failures,failures
        print('checked controls, render and all streams',page.name)
    finally:
        os.close(pi);os.close(po)
        try:child.wait(timeout=6)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=4)
if __name__=='__main__':
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True)as t:
        launch(ROOT/'demo'/sys.argv[1],t)
