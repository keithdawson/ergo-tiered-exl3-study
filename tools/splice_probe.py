"""Paired full forward with matched chunk boundaries on a dev-only session panel."""
import os
from pathlib import Path
import sys,json,hashlib,time,os
import numpy as np
import torch
from safetensors.torch import load_file
from kl_depth_probe import rp,save,layout,selection,pack,ROOT,SmallCache,process_chunks,score,AutoConfig
out=ROOT/'runs/early-splice'
mat=ROOT/'runs/splice-matrices'
profiles=['baseline','repeat','control_d3','candidate_d2']
def read(path):
    return json.loads(path.read_text(encoding='utf8'))
def signature(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def inputs():
    panel,N=selection()
    selected=read(ROOT/'runs/depth-a/design.json')
    assert [r['id'] for r in panel]==[r['id'] for r in selected['panel']]
    pilot=read(ROOT/'runs/night-design/pilot.json')['layers']
    keys={i:pilot[str(i)]['B'] for i in [1,3,4]}
    assert sum(map(len,keys.values()))==48
    paths={}
    for l,experts in keys.items():
        for e in experts:
            name=f'l{l:02d}e{e:03d}'
            ref=read(ROOT/'runs/pilot-metrics'/(name+'.json'))
            fresh=read(mat/(name+'.json'))
            for k in (2,3):
                tag=f'ship_up_d{k}'
                for field,value in fresh['scores'][tag].items():
                    assert np.isclose(value,ref['scores'][tag][field],rtol=.005,atol=1e-8),(name,tag,field)
                p=mat/f'{name}d{k}.safetensors'
                paths[p.name]=signature(p)
    return panel,N,keys,dict(panel=selected['panel'],profiles=profiles,N=N,matrices=paths,
             code={p.name:signature(p) for p in [Path(__file__),Path(rp.__file__),Path(__file__).with_name('kl_depth_probe.py')]})
@torch.no_grad()
def main():
    panel,N,keys,design=inputs()
    rows,n=layout(panel,profiles)
    # Build plans once and translate offsets; no profile shares a matmul with another profile.
    group=rp.plan_chunks(panel,65536,8192)
    plans=[]
    for j,profile in enumerate(profiles):
        for p in group:
            ix=[j*len(panel)+r for r in p['rows']]
            plans.append(dict(rows=ix,batches=[[r] for r in ix],profile=profile,
                              a=j*N+p['a'],z=j*N+p['z']))
    config=AutoConfig.from_pretrained(str(pack));config._attn_implementation='sdpa'
    torch.cuda.set_per_process_memory_fraction(.8)
    torch.backends.cuda.matmul.allow_tf32=False
    out.mkdir(exist_ok=True)
    marker=out/'design.json';progress=out/'progress.json'
    files=[Path(os.environ.get('ERGO_STATE_DIR', './scratch/route-state'))/('early-splice.'+ext) for ext in ('a','b')]
    if marker.exists():
        assert read(marker)==design
    else:
        assert not progress.exists() and not any(f.exists() for f in files)
        save(marker,design)
    state=read(progress) if progress.exists() else dict(layer=-1,chunks_done=[])
    if state.get('embedded'):
        assert all(f.stat().st_size==32768*n for f in files)
    states=[rp.StateFile(f,n,max(p['z']-p['a'] for p in plans)) for f in files]
    if not state.get('embedded'):
        off,dt,shape=rp.tensor_region(pack/'top.safetensors','tok_embeddings.weight')
        assert dt=='F32'
        emb=np.memmap(pack/'top.safetensors',dtype=np.float32,mode='r',offset=off,shape=tuple(shape))
        for p in group:
            ix,inv=np.unique(np.concatenate([panel[r]['ids'] for r in p['rows']]),return_inverse=True)
            vals=emb[ix][inv]
            for j in range(len(profiles)):
                states[0].write_host(p['a']+j*N,vals)
            del vals
        states[0].sync();del emb
        state['embedded']=True;save(progress,state)
    masks=SmallCache(config)
    for l in range(state['layer']+1,64):
        start=time.monotonic()
        layer=rp.Layer(config,l,pack/f'layer-{l:03d}.safetensors')
        variants={}
        for e in keys.get(l,[]):
            original=layer.experts[e]['down_proj']
            variants[e]=dict(baseline=original,repeat=original)
            for tag,k in [('control_d3',3),('candidate_d2',2)]:
                tensors=load_file(str(mat/f'l{l:02d}e{e:03d}d{k}.safetensors'),device='cuda:0')
                assert 'mul1' in tensors and tensors['trellis'].shape[-1]==k*16
                variants[e][tag]=tuple(tensors[s] for s in ('trellis','suh','svh'))
        def compute(i,p,h):
            for e,values in variants.items():
                layer.experts[e]['down_proj']=values[p['profile']]
            rp.attention_half(layer,masks,h,rows,p,p['a'])
            result=rp.ffn_half(layer,h)
            if not torch.isfinite(h).all():raise ValueError((l,i))
            if result is not None:
                # Preserve router IDs for diagnostics. Only aggregate comparisons leave this directory.
                path=out/f'route-{l:02d}-{i:02d}.npy'
                with path.open('wb') as f:
                    np.save(f,result[0])
                    f.flush();os.fsync(f.fileno())
        def commit(i):
            state['chunks_done'].append(i)
            save(progress,state)
            rp.log('layer',l,'chunk',i+1,'/',len(plans),round(time.monotonic()-start,1))
        process_chunks(plans,state['chunks_done'],states[l%2],states[(l+1)%2],compute,[],commit,release=torch.cuda.empty_cache)
        if l:
            idx=np.concatenate([np.load(out/f'route-{l:02d}-{i:02d}.npy') for i in range(len(plans))]).reshape(len(profiles),N,8)
            overlaps={}
            for j,profile in enumerate(profiles):
                overlaps[profile]=float((idx[0,:,:,None]==idx[j,:,None,:]).any(-1).mean())
            save(out/f'overlap-{l:02d}.json',overlaps)
            rp.log('overlap',overlaps)
        state.update(layer=l,chunks_done=[]);save(progress,state)
        del variants,layer
        masks.cache.clear();torch.cuda.empty_cache()
    for s in states:s.f.close()
    score(files[0],out,panel,N,profiles)
if __name__=='__main__':main()

