"""Evaluate the existing Gemma adapter after changing test-time support."""
import sqlite3,sys,os,tempfile
import unified1158 as u
import guard1157 as g
if __name__=='__main__':
    with tempfile.TemporaryDirectory()as tmp:
        u.overlay(tmp);u.configure()
        pins=g.pins
        def add(m):
            assert m==u.MODEL
            return dict(pins(m),swap=g.sha(g.Path(__file__)))
        g.pins=add
        if sys.argv[1]=='check':g.run(sys.argv[3:],sys.argv[2],True)
        else:g.run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
