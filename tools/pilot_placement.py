"""CPU-only comparison of per-rank EP4 placement policies. No changes to packs or public results."""
from pathlib import Path
import json
import numpy as np
import plan_tiered_exl3 as pl
from pilot_rare import rare
root=Path(__file__).resolve().parents[1]
out=root/'runs/night-design'
z=np.load(out/'stats.npz')
slices=np.load(out/'slices.npz')
labels=list(slices['labels'])
parts,tool=z['parts'],z['tools']
def share(a):return a/a.sum(-1,keepdims=True)
def mixture(k):
    return .70*share(parts[:,k]).mean(1)+.30*share(tool[:,k])
dispatch=mixture(0)
mass=mixture(1)
score=mixture(2)
lw,u,d=pl.load_sensitivity(next((root/'models').glob('Ergo*/tools/recipe.json')),None)
up,dn=pl.build_error_curves()
def power(U,D):return lw[:,None]*(np.take_along_axis(np.stack([up[k] for k in range(2,5)],1),U-2,axis=1)+np.take_along_axis(np.stack([dn[k] for k in range(2,5)],1),D-2,axis=1))
def stack(x):return np.repeat(x[:,None],256,1)
native=power(stack(u),stack(d))
base=(native*score).sum()
def noise(U,D):
    return float((power(U,D)*score).sum()/base)

def native_dp(target,guard):
    # Rank within layer and optimize across layers with the same gate-squared mixture.
    rank=np.argsort(-(score+guard*2),axis=1,kind='stable')
    gain=(power(stack(u*0+2),stack(d*0+2))-native)[:,0]
    benefits=np.take_along_axis(score,rank,axis=1).reshape(63,16,16).sum(2).cumsum(1)*gain[:,None]
    max_cost=round((target-2)*2016)
    prev=np.full(max_cost+1,-np.inf);prev[0]=0
    choices=[]
    for l in range(63):
        a=np.full((17,max_cost+1),-np.inf)
        for b in range((guard[l].sum()+15)//16,17):
            cost=b*(u[l]+d[l]-4)
            a[b,cost:]=prev[:len(prev)-cost]+(benefits[l,b-1] if b else 0)
        prev=a.max(0);choices.append(a.argmax(0))
    if not np.isfinite(prev.max()):raise ValueError("guards infeasible")
    pos=prev.argmax();hot=np.zeros_like(score,bool)
    for l in reversed(range(63)):
        b=choices[l][pos];hot[l,rank[l,:16*b]]=True;pos-=b*(u[l]+d[l]-4)
    assert not pos and hot[guard].all()
    return np.where(hot,u[:,None],2),np.where(hot,d[:,None],2)

def place(U,D,metric=dispatch,force=None):
    # Independent 76 GiB ceilings, with conservative 80 KiB per expert metadata.
    mib=4*(U+D)+80/1024
    gpu=np.zeros_like(mib,bool)
    if force is None:force=np.zeros_like(gpu)
    for r in range(4):
        remaining=76*1024
        for j in (-(metric/mib)[:,r*64:(r+1)*64]).ravel().argsort(kind='stable'):
            i,e=divmod(j,64);e+=64*r
            if force[i,e] or mib[i,e]>remaining:continue
            gpu[i,e]=True;remaining-=mib[i,e]
    size=(mib*gpu).reshape(63,4,64).sum((0,2))/1024
    assert np.all(size<=76)
    return ~gpu
zero=np.zeros_like(score,bool)
low=parts[:,0].sum(1)<500
top_tool=share(tool[:,1]).argsort(1)[:,-4:]
top_format=share(parts[:,1,labels.index('protected_formats')]).argsort(1)[:,-4:]
guard=low.copy()
for x in (top_tool,top_format):np.put_along_axis(guard,x,True,axis=1)
print('low',low.sum(),'guarded',guard.sum())
def report(name,U,D,cpu):
    rows[name]=dict(routed_gib=float((U+D).sum()/256),proxy=noise(U,D),cpu=int(cpu.sum()),
        k4cpu=int((((U==4)|(D==4))&cpu).sum()),k4gpu=int((((U==4)|(D==4))&~cpu).sum()),
        native=int(((U==u[:,None])&(D==d[:,None])).sum()),maxgpu=int(np.maximum(U,D)[~cpu].max()))
    masks[name]=cpu
rows={};masks={}
def explore():
    for bpw in (2.50,2.75,2.90):
        for kmax in (3,4):
            U,D,_=pl.solve_dual_bucket_dp(bpw,score,score,lw,up,dn,max_bits=kmax)
            report(f'{bpw}_optK{kmax}',U,D,place(U,D))
            if kmax==3:rare(U,D,bpw,dispatch,score,power,place,report)
        for label,protect in [('none',zero),('low',low),('guard',guard)]:
            U,D=native_dp(bpw,protect)
            report(f'{bpw}_native_{label}',U,D,place(U,D))
        report(f'{bpw}_mass',U,D,place(U,D,mass))
        # Force *every* K4 expert off GPU without changing the quantization schedule.
        wide=(U==4)|(D==4)
        report(f'{bpw}_all4cpu',U,D,place(U,D,force=wide))
        # Clamp to <=3 on GPU. First keep original precision for already-cold CPU experts,
        # then restore a few extra native K4 exceptions and charge for their dispatch.
        A,B=U.clip(max=3),D.clip(max=3)
        loss=(power(A,B)-power(U,D))*score
        initial=place(A,B)
        report(f'{bpw}_clamp',A,B,initial)
        for budget in (0,16,64,128):
            forced=initial&wide
            limit=np.zeros(63,int)
            left=budget
            for j in np.argsort(-loss.ravel(),kind='stable'):
                if not left or loss.flat[j]<=0:break
                l,e=divmod(j,256)
                if initial[l,e] or limit[l]>=4:continue
                forced[l,e]=True;limit[l]+=1;left-=1
            cpu=place(A,B,force=forced)
            report(f'{bpw}_rescue{budget}',np.where(cpu,U,A),np.where(cpu,D,B),cpu)
def replay(outfile):
    # Evaluate physical dispatch on the excluded sessions, with the unmodified router.
    dev=slices['dev']; keys=list(rows);mat=np.stack([masks[k] for k in keys])
    acc=np.zeros((len(keys),5))
    for l in range(63):
        idx=np.load(root/'runs/ergo-v2-5500k/routes'/f'layer-{l+1:02d}.idx.npy',mmap_mode='r')[dev]
        for j,c in enumerate(mat):
            misses=c[l,idx];calls=misses.sum(1)
            acc[j]+=np.array([calls.mean()/8,(calls>0).mean(),(calls>=2).mean(),(calls>=4).mean(),np.max([((idx//64==r)&~misses).sum(1).mean() for r in range(4)])])
    for k,x in zip(keys,acc/63):
        rows[k].update(dict(zip(['cpu_dispatch','any_cpu','two_cpu','four_cpu','max_rank_mean'],x.tolist())))
        print(k,round(rows[k]['routed_gib'],3),round(rows[k]['proxy'],4),rows[k]['k4cpu'],rows[k]['k4gpu'],round(x[0]*100,3),round(x[1]*100,2),flush=True)
    (out/outfile).write_bytes(json.dumps(rows,indent=1).encode())

if __name__=="__main__":
    explore()
    replay("placement.json")
