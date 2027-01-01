"""Pre-confirmation, explicitly approximate precision and runtime planning."""
from common import R
import math,json
v=json.loads((R/'B_development.json').read_text())
b={}
for name,x in v['estimates'].items():
 # variance components from paired Qwen development, scale only if both
 # independent groups and questions increase. Second scenario ignores that discount.
 n=x['clusters']
 def pred(article_factor):
  se=math.sqrt(x['seed_sd']**2/5+x['cluster_se']**2*article_factor)
  return dict(se=se,mde80=2.8*se,half95=1.96*se)
 b[name]=dict(pilot_seed_sd=x['seed_sd'],pilot_cluster_se=x['cluster_se'],sample_limited=pred(384/1536),article_limited=pred(n/48))
print(json.dumps(b['difference']))
(R/'B1_power.json').write_text(json.dumps(b,indent=2,sort_keys=True)+'\n')
