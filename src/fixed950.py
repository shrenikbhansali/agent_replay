"""Set a deterministic order for the travel simulator's set-valued error text.
Runs the unchanged 950 worker for both generating and checking.
"""
import os,sys
from pathlib import Path
if __name__=="__main__":
    worker=Path(__file__).with_name("live950.py")
    os.execve(sys.executable,[sys.executable,"-B",str(worker),*sys.argv[1:]],
                dict(os.environ,PYTHONHASHSEED="12"))
