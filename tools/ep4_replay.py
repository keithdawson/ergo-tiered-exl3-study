"""Evaluate dispatch-based EP4 permutations on frozen dev rows. No pack writes."""
import numpy as np
import json
import pilot_placement as p
from collections import defaultdict
from pathlib import Path
import heapq
rng=np.random.default_rng(8234)
folder=p.root/'runs/ep4-replay'
folder.mkdir(exist_ok=True)
# Stratify training signals by the existing 70/30 work/tool mixture.
train=p.slices['train']
ix=[]
for i in range(len(p.labels)):
    ix.extend(rng.choice(np.flatnonzero(train==i),1400,replace=True))
ix.extend(rng.choice(np.flatnonzero(p.slices['tool']),22800,replace=True))
ix=np.sort(ix)
dev=np.flatnonzero(p.slices['dev'])
assert not np.any(p.slices['dev'][ix])
devmask=p.slices['dev']
rows=[json.loads(s) for s in (p.root/'runs/ergo-v2-5500k'/'rows.jsonl').read_text().splitlines() if devmask[json.loads(s)['offset']]]
assert sum(r['length'] for r in rows)==len(dev)
# Group independent contexts for concurrency and consecutive positions for verification windows.
offset=np.cumsum([0]+[r['length'] for r in rows[:-1]])
lengths=np.array([r['length'] for r in rows])
def batches(c,t):
    which=rng.random((1024,len(rows))).argsort(1)[:,:c]
    start=offset[which]+(rng.random(which.shape)*(lengths[which]-t+1)).astype(int)
    return (start[:,:,None]+np.arange(t)).reshape(1024,c*t)
tests={f'C{c}T{t}':batches(c,t) for c,t in [(1,1),(2,1),(1,9),(2,9),(8,9)]}

def balanced(hot,pop):
    r=np.empty(256,int)
    loads=np.zeros(4)
    for tier in (True,False):
        order=np.flatnonzero(hot==tier)
        for chunk in order[(-pop[order]).argsort()].reshape(-1,4):
            r[chunk]=loads.argsort()
            loads[r[chunk]]+=pop[chunk]
    return r

def partition(x,hot,r,pop):
    # Cost is co-routed pairs on the same GPU. Only swap within a width pair.
    c=np.zeros((256,256),np.float64)
    i,j=np.triu_indices(8,k=1)
    z=x.astype(np.int32)
    c[:]=np.bincount((256*z[:,i]+z[:,j]).ravel(),minlength=65536).reshape(256,256)
    c+=c.T.copy()
    r=r.copy()
    # Constrain predicted total per-rank dispatch imbalance to 2% or starting spread.
    loads=np.bincount(r,pop,minlength=4)
    limit=max(np.abs(loads-.25).max()+1e-9,.005)
    for it in range(80):
        cost=c@np.eye(4)[r]
        move=cost[:,r]-cost[np.arange(256),r,None]
        delta=move+move.T-2*c
        rem=loads[r,None]-pop[:,None]+pop[None,:]
        ok=np.abs(rem-.25)<=limit
        delta[(r[:,None]==r)|(hot[:,None]!=hot)|~ok|~ok.T]=0
        a,b=divmod(int(delta.argmin()),256)
        if delta[a,b]>=0:break
        loads[r[a]],loads[r[b]]=rem[a,b],rem[b,a]
        r[a],r[b]=r[b],r[a]
    assert np.all(np.bincount(r,minlength=4)==64)
    assert np.all(np.bincount(r[hot],minlength=4)==hot.sum()/4)
    return r

def eviction(rank,mb,cap,policy):
    cpu=np.zeros_like(rank,bool)
    used=[]
    for r in range(4):
        room=cap*1024
        pop=p.dispatch
        if policy=='density':
            for q in np.where(rank==r,-pop/mb,np.inf).ravel().argsort():
                if rank.flat[q]!=r:break
                if mb.flat[q]<=room:room-=mb.flat[q]
                else:cpu.flat[q]=True
        else:
            # Remove least popular within each layer, minimizing next expected cumulative CPU bytes.
            ordered=[np.flatnonzero(rank[l]==r) for l in range(63)]
            order=[a[np.argsort(pop[l,a])] for l,a in enumerate(ordered)]
            q=[(pop[l,a[0]]*mb[l,a[0]],l,0) for l,a in enumerate(order)]
            heapq.heapify(q)
            room-=mb[rank==r].sum()
            while room<0:
                price,l,j=heapq.heappop(q)
                e=order[l][j]
                cpu[l,e]=True;room+=mb[l,e]
                if j+1<len(order[l]):
                    e=order[l][j+1]
                    heapq.heappush(q,(price+pop[l,e]*mb[l,e],l,j+1))
        used.append(mb[(rank==r)&~cpu].sum()/1024)
    assert max(used)<=cap
    return cpu

def trace(l):
    return np.load(p.root/'runs/ergo-v2-5500k'/'routes'/f'layer-{l+1:02}.idx.npy',mmap_mode='r')
def co(x,r):
    i,j=np.triu_indices(8,k=1)
    y=r[x]
    return np.mean(y[:,i]==y[:,j])
if __name__=='__main__':
    outputs={}
    for target in (2.75,2.82,2.90):
        u,d=p.native_dp(target,p.guard)
        mb=4*(u+d)+80/1024
        ranks={}
        for mode in ('balanced','anti'):
            layers=[]
            for l in range(63):
                hot=(u[l]>2)|(d[l]>2)
                r=balanced(hot,p.dispatch[l])
                if mode=='anti':r=partition(trace(l)[ix],hot,r,p.dispatch[l])
                layers.append(r)
            ranks[mode]=np.stack(layers)
        masks={(mode,cap,policy):eviction(rank,mb,cap,policy) for mode,rank in ranks.items() for cap in (72,76) for policy in ('density','minimax')}
        rec=defaultdict(list)
        for l in range(63):
            x=trace(l)[dev]
            for mode,r in ranks.items():
                rec[f'{mode}_collisions'].append(co(x,r[l]))
            for name,batch in tests.items():
                ids=x[batch].reshape(len(batch),-1)
                active=np.zeros((len(ids),256),np.float32)
                active[np.arange(len(ids))[:,None],ids]=1
                for mode,r in ranks.items():
                    hot=active@np.eye(4,dtype=np.float32)[r[l]]
                    rec[f'{mode}_{name}_max'].append(hot.max(1).mean())
                if name not in ('C1T9','C2T9','C8T9'):continue
                for (mode,cap,policy),cpu in masks.items():
                    gpus=np.eye(4)[ranks[mode][l]]*(~cpu[l])[:,None]
                    # Unique expert bytes and idealized bandwidth, no overhead, no overflow.
                    cost=mb[l]*2**20/1000
                    traffic=active@(cost[:,None]*np.column_stack([gpus,cpu[l]])).astype('f')
                    gpu=traffic[:,:4].max(1)/1500
                    host=traffic[:,4]/900
                    key=f'{mode}_{cap}_{policy}_{name}'
                    rec[key+'_us'].extend(np.maximum(gpu,host))
                    rec[key+'_stall'].extend(np.maximum(host-gpu,0))
                    rec[key+'_cpu'].extend(host>gpu)
        def summarize(a):return dict(mean=float(np.mean(a)),p95=float(np.percentile(np.asarray(a,dtype=float),95)))
        s={k:summarize(v) for k,v in rec.items()}
        outputs[str(target)]=s
        np.savez_compressed(folder/f'{target}.npz',u=u,d=d,balanced=ranks['balanced'],anti=ranks['anti'],
            **{f'{m}_{c}_{b}':x for (m,c,b),x in masks.items()})
        (folder/'replay.json').write_text(json.dumps(outputs,indent=2))
        print(target,'mean',[(k,round(v['mean'],4)) for k,v in s.items() if k.endswith('collisions') or k.endswith('_max') or ('anti_72' in k and 'C8T9' in k)],flush=True)
    
