"""Build the standalone atlas from staged aggregate files."""
from pathlib import Path
from order import arrange
import numpy as np
import gzip,base64,json,hashlib
here=Path(__file__).resolve().parent
data=here/'data'
z=np.load(data/'routing.npz')
m=z['mass'].sum(2)
s=m/m.sum(2,keepdims=True)
assert np.isfinite(s).all()
counts=z['counts']
assert (counts.sum(2)==8*z['tokens_split'].sum(1)[:,None]).all()
assert counts.shape==(90,63,256)
tm=z['tool_mass'].sum(1)
items={}
def add(name,x,fmt='f8'):
    x=np.ascontiguousarray(x,dtype='<'+fmt)
    items[name]=(fmt,x.size,x.tobytes())
add('share',s)
add('counts',counts,'u4')
add('tokw',m.sum(0)/m.sum((0,2))[:,None])
add('tool',tm/tm.sum(1,keepdims=True))
add('pins',z['pins'],'u1')
schemes={'hawk_308v2':'Hawk 3.08 v2 (= Hawk-Match / Arm C)','v3_385':'v3-385','arm2':'Arms A, B'}
for k in schemes:
    for side in ['u','d']:add(side+k,z[side+'_'+k],'u1')
for key,x in zip('ABC',np.load(data/'wave7.npz')['down_error']):add('w7'+key,x)
add('pairs',np.load(data/'pairs.npz')['js'],'f4')
order=arrange(z,np.load(data/'pairs.npz')['js'])
assert sorted(i for group in order for i in group['ids'])==list(range(90))
meta=dict(groups=order,domains=z['domains'].tolist(),tokens=z['tokens_split'].sum(1).tolist(),keep=z['keep'].tolist(),
    widths=schemes,depth=json.loads((data/'depth.json').read_text()),wave7=json.loads((data/'wave7.json').read_text(encoding='utf-8')),
    presets=[['agentic_tool_use','contrast_fiction','Tool use / Fiction'],['cuda_kernels','contrast_cooking','CUDA / Cooking'],
             ['lang_ja','lang_fr','Japanese / French'],['nemotron_math','contrast_philosophy','Math / Philosophy'],
             ['agentic_coding','agentic_tool_use','Coding / Tool use']],
    layout=[[key,v[0],v[1]] for key,v in items.items()])
raw=b''.join(v[2] for v in items.values())
def text(f):return (here/f).read_text(encoding='utf8')
html=text('index.template').replace('@CSS@',text('style.css')).replace('@APP@',text('atlas.js').replace('/* OUTLIERS */',text('outliers.js'))).replace('@DATA@',json.dumps(meta,ensure_ascii=True,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')).replace('@BLOB@',base64.b64encode(gzip.compress(raw,6,mtime=0)).decode())
(here/'atlas.html').write_bytes(html.encode())
print('atlas bytes',len(html.encode()),hashlib.sha256(html.encode()).hexdigest())

