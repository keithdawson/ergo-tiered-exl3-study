"""Cluster bootstrap paired changes on a diagnostic panel. No tuning on the sealed set."""
from pathlib import Path
import sys,json,numpy as np
out=Path(__file__).resolve().parents[1]/'runs'/(sys.argv[1] if len(sys.argv)>1 else 'depth-a')
config=json.loads((out/'design.json').read_text())
m=np.load(out/'metrics.npy',allow_pickle=False)
p=config['profiles']
rows=config['panel']
assert m.shape==(len(rows),len(p),4,3,5) and np.isfinite(m).all()
assert np.all(m[...,0]==m[:,:1,:,:,0])
assert m[:,0,:,:,1:3].max()==0
assert sum(r['tools'] for r in rows)==m[:,0,:,2,0].sum()
assert sum(r['assistant'] for r in rows)==m[:,0,:,:,0].sum()
assert sum(r['length'] for r in rows)==config['N']
groups,idx=np.unique([r['group'] for r in rows],return_inverse=True)
boot=np.random.default_rng(1157).multinomial(len(groups),np.ones(len(groups))/len(groups),3000)
report={}
for kind,markers in [('assistant',[1,2]),('tool',[2]),('non_tool',[1])]:
    for name,positions in [('all',[0,1,2,3]),('1-512',[0]),('513-2048',[1]),('2049-4096',[2]),('4097-8192',[3])]:
        subset=m[:,:,positions][:,:,:,markers].sum((2,3))
        summed=np.zeros((len(groups),len(p),5))
        np.add.at(summed,idx,subset)
        count=summed[:,0,0]
        if not count.sum():continue
        result=dict(n=int(count.sum()),groups=int((count>0).sum()),profiles={})
        den=boot@count; valid=den>0
        for i,profile in enumerate(p):
            x=summed[:,i].sum(0)/count.sum()
            v=dict(kl=x[1],disagreement=x[2],nll=x[3],accuracy=x[4])
            if 'uniform' in p:
                diff=summed[:,p.index('uniform'),1]-summed[:,i,1]
                samples=(boot[valid]@diff)/den[valid]
                v.update(kl_removed_vs_uniform=diff.sum()/count.sum(),ci95=np.quantile(samples,[.025,.975]).tolist())
            result['profiles'][profile]=v
        report[f'{kind}/{name}']=result
        if name=='all':
            print(kind,'n',result['n'],'groups',result['groups'])
            for k,v in result['profiles'].items():print(k,round(v['kl'],6),round(v.get('kl_removed_vs_uniform',0),6),np.round(v.get('ci95',[]),6))
(out/'bands.json').write_bytes(json.dumps(report,indent=1,allow_nan=False).encode())

