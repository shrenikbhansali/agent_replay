"""Produce an isolated local ScienceWorld 1.3.0 build using the exact declared Scala compiler and library versions."""
from trace499 import ROOT,Path,json,os,sha,hx,put
import zipfile,tempfile,time,subprocess
DIR=ROOT/'.bench/sci523'
DEST=ROOT/'results/program/523'
SRC=ROOT/'external/cl-code/allenai--ScienceWorld'
LIST=ROOT/'env/science523.sha256'
PLAN=ROOT/'notes/523_pre.md'
JAR=DIR/'scienceworld.jar'
SUPPORT=DEST/'built.json'
API=('__init__.py','constants.py','scienceworld.py','tasks.json','utils.py','object_type_ids.tsv')
def sources():
    return {str(f.relative_to(ROOT)):sha(f)for f in (Path(__file__),ROOT/'src/fetch523.py',LIST,PLAN,*[SRC/'scienceworld'/k for k in API])}
def jars():
    rows=[]
    for line in LIST.read_text().splitlines():
        key,n=line.split();p=ROOT/n
        assert sha(p)==key
        if p.suffix=='.jar':rows.append(p)
    assert len(rows)==5
    return rows
def build():
    start=time.monotonic()
    r=subprocess.check_output(['git','-C',str(SRC),'rev-parse','HEAD']).decode().strip()
    assert r=='e8216d6044e8e39be9fcb185e3b2dfb602584b52'
    files=jars()
    java='/usr/lib/jvm/jre-1.8.0/bin/java'
    print('prepare',r,flush=True)
    with tempfile.TemporaryDirectory()as f:
        temp=Path(f)
        subprocess.run(['tar','xf',str(DIR/'simulator-src.tar'),'-C',f],check=True)
        conf=(temp/'simulator/build.sbt').read_text()
        assert all(x in conf for x in ('1.3.0','2.12.9','2.0.0','0.10.3'))
        units=sorted((temp/'simulator/src/main').rglob('*.scala'));assert len(units)==182
        lib=':'.join(map(str,files))
        cls=temp/'classes';cls.mkdir()
        args=[java,'-XX:ActiveProcessorCount=4','-Xmx6g','-cp',lib,'scala.tools.nsc.Main','-encoding','UTF-8',
                        '-classpath',lib,'-d',str(cls),*map(str,units)]
        subprocess.run(args,check=True)
        entries={p.relative_to(cls).as_posix():p.read_bytes()for p in cls.rglob('*')if p.is_file()}
        assert 'scienceworld/runtime/pythonapi/PythonInterface.class'in entries
        classes=len(entries)
        for path in files:
            if path.name.startswith(('scala-reflect','scala-compiler')):continue
            with zipfile.ZipFile(path)as dep:
                for p in dep.namelist():
                    if p.endswith('/') or p.startswith('META-INF/'):continue
                    if p in entries:assert entries[p]==dep.read(p),p
                    entries[p]=dep.read(p)
        entries['META-INF/MANIFEST.MF']=b'Manifest-Version: 1.0\r\nImplementation-Version: 1.3.0\r\nMain-Class: scienceworld.runtime.pythonapi.PythonInterface\r\n\r\n'
        with zipfile.ZipFile(JAR,'x')as out:
            for name,payload in sorted(entries.items()):out.writestr(zipfile.ZipInfo(name),payload,compress_type=zipfile.ZIP_DEFLATED)
    print('compiled',classes,len(entries),sha(JAR),flush=True)
    print(put(SUPPORT,dict(commit=r,pins=sources(),jar=sha(JAR),time=time.monotonic()-start,job=os.environ['SLURM_JOB_ID'],
                 java=java,n=classes,entries=len(entries))))
if __name__=='__main__':
    os.umask(0o077);build()
