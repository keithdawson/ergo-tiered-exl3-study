"""Run after rebuilding with Python -B. Check numerical invariants, browser payload and headline results."""
from pathlib import Path
import base64, csv, json, gzip, re
import numpy as np
from xml.etree import ElementTree
root=Path(__file__).resolve().parent
data=root/'data'
z=np.load(data/'routing.npz',allow_pickle=False)
n=z['counts']
tokens=z['tokens_split'].sum(1)
assert n.shape==(90,63,256) and tokens.sum()==5500000
assert (n.sum(-1)==8*tokens[:,None]).all() and (n<=tokens[:,None,None]).all()
assert (z['tokens_split'].sum(0)==[4319573,1180427]).all()
assert (z['tool_tokens']==[47731,8473]).all()
assert int(z['pins'].sum())==843 and int(z['primary'].sum())==96
html=(root/'atlas.html').read_text(encoding='utf8')
assert "connect-src 'none'" in html and '<script src=' not in html
meta=json.loads(re.search(r'<script id="meta"[^>]*>(.*?)</script>',html).group(1))
payload=gzip.decompress(base64.b64decode(re.search(r'<script id="blob"[^>]*>(.*?)</script>',html).group(1)))
pos=0
a={}
for key,fmt,size in meta['layout']:
    a[key]=np.frombuffer(payload,dtype='<'+fmt,count=size,offset=pos)
    pos+=a[key].nbytes
assert pos==len(payload)
np.testing.assert_array_equal(n.ravel(),a['counts'])
m=z['mass'].sum(2)
s=m/m.sum(-1,keepdims=True)
np.testing.assert_allclose(a['share'],s.ravel(),rtol=1e-12)
np.testing.assert_allclose(a['tokw'],(m.sum(0)/m.sum((0,2))[:,None]).ravel(),rtol=1e-12)
assert 'measured' not in meta and 'ess' not in a
assert len(z['meas_layer'])==1282 and len(set(zip(z['meas_layer'].tolist(),z['meas_expert'].tolist())))==1264
for i,key in enumerate(['hawk_308v2','v3_385','arm2']):
    u,d=a['u'+key],a['d'+key]
    assert (u+d).sum()/256==[385,385,383.10546875][i]
assert len(a['pairs'])==4005*63
j=a['pairs'].reshape(4005,63)
assert j.min()>=0 and j.max()<=np.log(2)
for idx in np.linspace(0,len(j)-1,21,dtype=int):
    l,r=np.array(np.triu_indices(90,1))[:,idx]
    p,q=s[l],s[r]
    avg=(p+q)*.5
    divergence=sum((b*np.log(b.clip(min=1e-300)/avg.clip(min=1e-300))).sum(-1) for b in (p,q))*.5
    np.testing.assert_allclose(divergence,j[idx],atol=3e-8,rtol=1e-7)
for split,nl,no in [('fit',279,29),('holdout',226,29),('pooled',276,34)]:
    with (data/f'pairs-{split}.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==4005
    peak=np.array([int(x['peak_layer']) for x in rows])
    lang=np.array([sum('lang_' in x[d] for d in ('a','b')) for x in rows])
    assert ((lang==2)&(peak>=48)).sum()==nl and ((lang==0)&(peak>=48)).sum()==no
with (data/'predictors.csv').open() as f:models=list(csv.DictReader(f))
assert len(models)==70
p=next(x for x in models if x['outcome']=='primary_E' and x['feature']=='log_ess')
assert int(p['tested'])==93 and round(float(p['increment']),3)==.240
cells=np.argwhere(z['primary'])
for low,median in [(True,-4.13),(False,-1.58)]:
    sample=[z['e_over_a'][l,e] for l,e in cells if (z['ess'][l,e]<8192)==low]
    assert round((np.median(sample)-1)*100,2)==median
w=np.load(data/'wave7.npz',allow_pickle=False)['down_error']
assert w.shape==(3,63,256) and np.isfinite(w).all() and (w>0).all()
for i,k in enumerate('ABC'):np.testing.assert_array_equal(a['w7'+k],w[i].ravel())
W=json.loads((data/'wave7.json').read_text(encoding='utf8'))
assert meta['wave7']==W
assert [round(W['results'][0]['kl'][k],6) for k in ('A','B','C')]==[0.010709,0.01103,0.011595]
assert (z['u_arm2']+z['d_arm2']).sum()/256==W['routed_gib']['A'] and W['routed_gib']['C']==385
assert round(float(np.median(w[1]/w[0])),3)==0.973
for f in (root/'figures').glob('*.svg'):
    ElementTree.parse(f)
print('PASS: source aggregates, browser arrays, 21 independent JSD profiles, 12,015 pair rows, calibration and figures')

