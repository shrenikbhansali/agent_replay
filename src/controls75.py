from stability_report import controls75
import stats_io as io
rows=controls75()
for r in rows:
    if r['setting']=='same':print(r)
io.write('migration/consistency75.csv',rows)
