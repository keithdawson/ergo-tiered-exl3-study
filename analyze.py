"""Compute all 4,005 pair profiles from routing aggregates. No corpus or network."""
from pathlib import Path
import numpy as np
import json,csv
here=Path(__file__).resolve().parent
data=here/'data'
z=np.load(data/'routing.npz')
names=list(z['domains'])
langs=np.array(['lang_' in d for d in names])
latin=np.array([d.split('_')[-1] in 'cs da es fi hu id it nl no pl pt sv tr vi de fr'.split() and l for d,l in zip(names,langs)])
assert langs.sum()==26
def h(x):return -(x*np.log(np.maximum(x,1e-300))).sum(-1)
def norm(a):return a/a.sum(-1,keepdims=True)
def bands(v):return [float(a.mean()) for a in np.split(v,[15,31,47])]
a,b=np.triu_indices(90,1)
groups={'languages':langs[a]&langs[b],'other':~langs[a]&~langs[b],
        'latin':latin[a]&latin[b],'cross':langs[a]^langs[b],
        'keepLanguages':(langs&z['keep'].astype(bool))[a]&(langs&z['keep'].astype(bool))[b]}
tot=z['tokens_split'].sum(1)
matched=np.maximum(tot[a],tot[b])<=1.5*np.minimum(tot[a],tot[b])
groups.update(sizeLang=groups['languages']&matched,sizeOther=groups['other']&matched)
out={}
for i,split in enumerate(('fit','holdout','pooled')):
    mass=z['mass']
    m=mass[:,:,i] if i<2 else mass.sum(2)
    s=norm(m);ent=h(s);p=norm(m.sum(0))
    j=h(.5*(s+p))-.5*(ent+h(p))
    pairs=np.empty((len(a),63))
    for start in range(0,len(a),64):
        k=slice(start,start+64)
        pairs[k]=h(.5*(s[a[k]]+s[b[k]]))-.5*(ent[a[k]]+ent[b[k]])
    med=np.median(j,axis=0)
    out[split]=dict(pool=med.tolist(),bands=bands(med))
    for key,sel in groups.items():
        v=pairs[sel];peak=v.argmax(1)+1
        out[split][key]=dict(n=len(v),late=int((peak>=48).sum()),last=int((peak==63).sum()),
                             curve=np.median(v,0).tolist(),peaks=np.bincount(peak,minlength=64)[1:].tolist())
    with (data/f'pairs-{split}.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['a','b','peak_layer','L1_15','L16_31','L32_47','L48_63']+[f'L{k}' for k in range(1,64)])
        for l,r,v in zip(a,b,pairs):
            w.writerow([names[l],names[r],int(v.argmax()+1),*np.round(bands(v),8),*v.round(8)])
    print(split,[(k,out[split][k]['n'],out[split][k]['late'],out[split][k]['last']) for k in groups])
    if i==2:
        np.savez_compressed(data/'pairs.npz',js=pairs.astype('<f4'))
        ranking=np.argsort(-s,axis=-1,kind='stable')[:,:,:32]
        with (data/'neighbors.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['domain','band','nearest','mean_js_nats','mean_top32_shared'])
            for d in range(90):
                for lo,hi in ((1,63),(1,15),(16,31),(32,47),(48,63)):
                    ix=np.where((a==d)|(b==d))[0]
                    dist=pairs[ix,lo-1:hi].mean(1); k=ix[dist.argmin()]
                    n=int(a[k]+b[k]-d)
                    overlap=np.mean([len(set(ranking[d,j])&set(ranking[n,j])) for j in range(lo-1,hi)])
                    w.writerow([names[d],f'{lo}-{hi}',names[n],round(dist.min(),7),round(overlap,2)])
# Sampling stability of domain shares
s0,s1=norm(mass[:,:,0]),norm(mass[:,:,1])
aa,bb=s0-1/256,s1-1/256
corr=(aa*bb).sum(2)/np.sqrt((aa**2).sum(2)*(bb**2).sum(2))
out['stability']=dict(median=float(np.median(corr)),p10=float(np.percentile(corr,10)),
                     byDomain=np.median(corr,axis=1).tolist())
(data/'depth.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')

