import hashlib, json, sys, time
from pathlib import Path
import torch
root=Path(__file__).resolve().parent
hw=root.parent/"AI4Science-HW2"
sys.path.insert(0,str(hw))
from src.run_hierarchy import load_models, correlated_noise, verify
from torch import nn
draft=root/"bus/draft_1.md"
cfg=json.loads(draft.read_text(encoding="utf-8").split("CONFIG: ")[1].splitlines()[0])
assert json.loads((root/"bus/offers_1.json").read_text(encoding="utf-8"))["selected_id"]=="local:0"
assert len(cfg)<=12
folder=hw/"results/hierarchy"
models=load_models(11,"cuda:0",folder)
rows=[]
with torch.inference_mode():
 for groups,k,rho in cfg:
  assert groups in (1,2,4) and k in (1,2,4) and rho in (0,.25,.5,.75,1)
  torch.manual_seed(110101)
  counts=dict(coarse=0,flow_map=0)
  costs=[]
  hooks=[]
  for key in counts:
   def count(*args,key=key): counts[key]+=1
   hooks.append(models[key].register_forward_hook(count))
   for mod in models[key].modules():
    if isinstance(mod,nn.Linear):
     hooks.append(mod.register_forward_hook(lambda m,a,y:costs.append(2*y.numel()*m.in_features)))
  torch.cuda.synchronize()
  start=time.perf_counter()
  c=models['coarse'].sample(20000,'cuda:0')
  pieces=[]
  for g in range(groups):
   z=correlated_noise(20000,rho,'cuda:0')
   x=models['flow_map'].sample(z,c,k)
   pieces.append(x[:,g*4//groups:(g+1)*4//groups])
  samples=torch.cat(pieces,1)>0
  torch.cuda.synchronize()
  elapsed=time.perf_counter()-start
  for h in hooks:h.remove()
  assert counts==dict(coarse=1,flow_map=groups*k)
  v=verify(samples.cpu().numpy())
  rows.append(dict(groups=groups,k=k,rho=rho,nfe=sum(counts.values()),calls=counts,seconds=elapsed,inference_flops=sum(costs),training_flops=0,joint_tv=v['metrics']['joint_tv'],verification=v))
front=[i for i,a in enumerate(rows) if not any((b['joint_tv']<=a['joint_tv'] and b['inference_flops']<=a['inference_flops'] and (b['joint_tv'],b['inference_flops'])!=(a['joint_tv'],a['inference_flops'])) for b in rows)]
result=dict(config_sha256=hashlib.sha256(draft.read_bytes()).hexdigest(),checkpoint_sha256=hashlib.sha256((folder/'models_seed11.pt').read_bytes()).hexdigest(),rows=rows,pareto_indices=front)
(root/'evidence/results.json').write_text(json.dumps(result,indent=2))
print(json.dumps([{key:r[key] for key in ('groups','k','rho','joint_tv','inference_flops','nfe','seconds')}|{'accepted':r['verification']['accepted']} for r in rows]))
