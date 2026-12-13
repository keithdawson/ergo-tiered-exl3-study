"""Evaluate paired candidate vs re-encode control vs unchanged HBP with group bootstrap."""
from pathlib import Path
import json
import numpy as np
from itertools import product

out=Path(__file__).resolve().parents[1]/'runs/early-splice'
def read(p):return json.loads((out/p).read_text('utf8'))
design=read('design.json')
assert read('progress.json')['layer']==63
assert design['profiles']==['baseline','repeat','control_d3','candidate_d2']
groups,idx=np.unique([r['group'] for r in design['panel']],return_inverse=True)
m=np.load(out/'metrics.npy')
assert np.isfinite(m).all() and np.all(m[...,0]==m[:,:1,:,:,0])
assert m[:,0,:,2,0].sum()==16044 and m[:,0,:,:,0].sum()==48748
overlap={i:read(f'overlap-{i:02d}.json') for i in range(1,64)}
assert all(v['baseline']==1 for v in overlap.values())
rng=np.random.default_rng(1852)
w=rng.multinomial(len(groups),np.repeat(1/len(groups),len(groups)),10000)
report={}
for kind,select in [('assistant',[1,2]),('tool',[2]),('other',[1])]:
    for pos,bins in [('all',[0,1,2,3]),('1-512',[0]),('513-2048',[1]),('2049-4096',[2]),('4097-8192',[3])]:
        arr=m[:,:,bins][:,:,:,select].sum((2,3))
        sums=np.zeros((len(groups),4,5))
        np.add.at(sums,idx,arr)
        n=sums[:,0,0]
        if not n.sum():continue
        den=w@n
        valid=den>0
        def diff(x):
            lo,hi=np.quantile((w[valid]@x)/den[valid],[.025,.975])
            return [x.sum()/n.sum(),lo,hi]
        data=dict(n=int(n.sum()),groups=int((n>0).sum()))
        for j,key in enumerate(('kl','disagreement','nll','accuracy'),1):
            data[key]=dict(zip(design['profiles'],(sums[:,:,j].sum(0)/n.sum()).tolist()))
            data[key]['d2_minus_d3']=diff(sums[:,3,j]-sums[:,2,j])
            data[key]['d2_minus_hbp']=diff(sums[:,3,j]-sums[:,0,j])
        report[kind+'/'+pos]=data
        if pos=='all':print(kind,n.sum(),data['kl'],data['accuracy'])
print('final overlap',overlap[63])
(out/'paired.json').write_bytes(json.dumps(dict(by_group=report,overlap=overlap),indent=1,allow_nan=False).encode())

