"""Audit study 184 as in 182 with the same evaluation population."""
from cl_reopen import ROOT,TYPES,runname
import cl_reopen_report as report
import cl_duration_report as source
import argparse
def locate(m,s,h,k):
    x,=ROOT.glob(f'runs/long_{runname(m,s,h,k)}_*/complete.json')
    return x.parent
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['olmo1','smol17'])
    a=p.parse_args()
    source.cycles=2
    report.earlier=source.read
    report.parent=source.path
    report.locate=locate
    report.collect(a.model,TYPES[:3],suffix='_long')
