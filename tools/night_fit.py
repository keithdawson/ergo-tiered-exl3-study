"""Freeze v2 development exclusions, derive trace statistics and pick a stratified BF16 pilot."""
from pathlib import Path
import json,random,sys
import numpy as np
from tokenizers import Tokenizer
from safetensors import safe_open
import plan_tiered_exl3 as pl

root=Path(__file__).resolve().parents[1]
pack=next((root/'models').glob('Ergo*'))
out=root/'runs/night-design'
out.mkdir(exist_ok=True)
fit=root/'ergo_calib_corpus/v2/fit'
run=root/'runs/ergo-v2-5500k'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,x):p.write_bytes((json.dumps(x,indent=1)+'\n').encode())
panel=read(root/'runs/depth-a/design.json')['panel']
groups=set(r['group'] for r in panel)
manifest=read(fit/'manifest.json')['domains']
labs=sorted(k for k,v in manifest.items() if v['group']!='contrast')
rows=[json.loads(l) for l in (run/'rows.jsonl').read_text('utf8').splitlines()]
meta={r['id']:r for r in rows}
dev=np.zeros(5500000,bool)
train=np.full(len(dev),-1,np.int16)
tool=np.zeros_like(dev)
tok=Tokenizer.from_file(str(pack/'tokenizer.json'))
candidates=[]
for i,d in enumerate(labs):
    for line in (fit/'data'/f'{d}.jsonl').open(encoding='utf8'):
        r=json.loads(line); m=meta[r['id']];a=m['offset'];z=a+m['length']
        if r['split_group'] in groups:
            if r['id'] in {p['id'] for p in panel}:dev[a:z]=True
            continue
        candidates.append(r)
        train[a:z]=i
        if '<ctrl3>' in r['text']:
            ids=np.array(tok.encode(r['text'],add_special_tokens=False).ids)
            for b,e in zip(np.flatnonzero(ids==tok.token_to_id('<ctrl3>')),np.flatnonzero(ids==tok.token_to_id('<ctrl4>')),strict=True):
                tool[a+b:a+e+1]=True
assert dev.sum()==136446 and not np.any(dev&(train>=0))
rng=random.Random(862)
# Require a mixture of specialist, language and general tasks even in the smaller H pilot.
def sample(size):
    sets={'agentic':.40,'reason':.16,'languages':.10,'work':.34}
    result=[]
    for key,fraction in sets.items():
        rr=[r for r in candidates if r['bucket']==key]
        rng.shuffle(rr)
        by_d={}
        for r in rr:by_d.setdefault(r['domain'],[]).append(r)
        consumed={d:0 for d in by_d}
        while by_d and sum(consumed.values())<size*fraction:
            d=min(by_d,key=lambda d:consumed[d])
            r=by_d[d].pop()
            consumed[d]+=r['tokens'];result.append(r)
            if not by_d[d]:del by_d[d]
    print('fit',size,len(result),sum(r['tokens'] for r in result),'prefix',sum(r['tokens'] for r in result if r.get('session_excerpt')),'full agent',sum(r['tokens'] for r in result if r['domain'].startswith('agentic_') and not r.get('session_excerpt')))
    save(out/f'fit-{size}.json',[r['id'] for r in result])
    return {r['id'] for r in result}
short=sample(360000);sample(1550000)
use=np.zeros_like(dev)
for r in rows:
    if r['id'] in short:use[r['offset']:r['offset']+r['length']]=True
np.savez_compressed(out/'slices.npz',train=train,dev=dev,tool=tool,short=use,labels=labs)
# Collect both counts (execution) and gate powers (quality).
def calc(l):
    f=run/'routes'/f'layer-{l:02}'
    ix,w=[np.load(str(f)+e,mmap_mode='r') for e in ['.idx.npy','.w.npy']]
    parts=np.zeros((3,len(labs)+1,256))
    for a in range(0,len(train),500000):
        s=slice(a,a+500000)
        key=(256*(train[s].astype(np.int32)[:,None]+1)+ix[s]).ravel()
        mass=w[s].astype(np.float64).ravel()
        for k,m in enumerate([None,mass,mass*mass]):
            parts[k]+=np.bincount(key,m,minlength=parts[k].size).reshape(parts[k].shape)
    def sub(sel):
        x=ix[sel].ravel();y=w[sel].astype(np.float64).ravel()
        return np.stack([np.bincount(x,m,minlength=256) for m in [None,y,y*y]])
    return parts[:,1:],sub(tool),sub(use),sub(dev)
sfile=out/'stats.npz'
if not sfile.exists():
    parts,tools,cal,held=map(np.stack,zip(*(calc(l) for l in range(1,64))))
    np.savez_compressed(sfile,parts=parts,tools=tools,cal=cal,held=held)
z=np.load(sfile);parts,tools,cal,held=[z[k] for k in ('parts','tools','cal','held')]
assert np.all(parts[:,0].sum((1,2))==(train>=0).sum()*8)
print('training tokens',int((train>=0).sum()),'tools',int(tool.sum()),flush=True)
def share(a):return a/a.sum(-1,keepdims=True)
keep=share(parts[:,1]);tm=share(tools[:,1])
mix=.7*keep.mean(1)+.3*tm
lw,u,d=pl.load_sensitivity(pack/'tools/recipe.json',None)
up,dn=pl.build_error_curves()
savebits=u+d-4
change=lw*(up[2]+dn[2]-np.choose(u-2,[up[2],up[3],up[4]])-np.choose(d-2,[dn[2],dn[3],dn[4]]))
def rank(cost,cap):
    left=9664;mask=np.zeros_like(mix,bool)
    for j in (cost/savebits[:,None]).ravel().argsort(kind='stable'):
        l,e=divmod(j,256)
        if left>=savebits[l] and mask[l].sum()<cap:
            mask[l,e]=True;left-=savebits[l]
        if left==0:break
    assert not left
    return mask
old=rank(np.maximum(keep.max(1),tm),80)
new=rank(change[:,None]*mix,256)
pilot={}
for l in (1,3,4,5,7,16,19,35,39,40,60,63):
    i=l-1
    sv=np.zeros(256)
    with safe_open(str(pack/f'layer-{l:03d}.safetensors'),framework='np') as f:
        for e in range(256):
            sv[e]=np.linalg.norm(f.get_tensor(f'layers.{l}.feed_forward.down_proj.{e}.svh').astype('f'))
    chosen={}
    def add(tag,order,count):
        for e in order:
            e=int(e)
            if e in chosen or cal[i,0,e]<120 or held[i,0,e]<32:continue
            chosen[e]=dict(tag=tag,fit_count=int(cal[i,0,e]),tool_count=int(tools[i,0,e]),down_svh_norm=float(sv[e]),cap80=bool(old[i,e]),neon=bool(new[i,e]))
            count-=1
            if not count:return
    if l==5:add('previous-control',[0,206],2)
    add('tool',(-tm[i]).argsort(),3)
    add('scale',(-sv).argsort(),3)
    add('disagree',[e for e in (-mix[i]).argsort() if old[i,e]!=new[i,e]],4)
    add('cold',mix[i].argsort(),2)
    add('random',rng.sample(range(256),256),16-len(chosen))
    assert len(chosen)==16
    pilot[str(l)]={'B':sorted(chosen),'selection':chosen,'native':[int(u[i]),int(d[i])]}
save(out/'pilot.json',{'layers':pilot})
print('pilot',sum(len(v['B']) for v in pilot.values()),'experts')

