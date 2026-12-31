"""Optional source authentication of the anonymous order witnesses in the extracted package."""
from pathlib import Path
import sys,json
from rank2.bundle_audit import rebuild_gsm
from rank2.receipt import source,read,package,E

if __name__=='__main__':
    assert __debug__
    x=rebuild_gsm(Path(sys.argv[1]),read(E/'gsm_inputs.json'),None)
    print('GSM8K, eight source files and source-level sparse edit check',source('gsm',read(package('gsm')),x))
