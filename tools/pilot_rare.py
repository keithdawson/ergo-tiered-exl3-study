"""Ablate a few sensitive CPU-only matrices over optimized K<=3 schedules.
Does not charge these 4-bit exceptions to GPU memory. Report actual extra bytes."""
import numpy as np

def rare(U,D,target,metric,score,power,place,report):
    cpu0=place(U,D)
    base=power(U,D)
    # Upgrade both matrices in an exceptional pair; no more than two per layer.
    candidate=np.full_like(U,4)
    gain=(base-power(candidate,candidate))*score
    for mode in ['already_cpu','top_gain','bounded']:
        chosen=np.zeros_like(cpu0)
        shortlist=np.where(cpu0,gain,0.) if mode=='already_cpu' else gain
        order=np.argsort(-shortlist.ravel(),kind='stable')
        denominator=63
        charged=0.
        for j in order:
            l,e=divmod(int(j),256)
            if shortlist[l,e]<=0:break
            if chosen[l].sum()>=2:continue
            extra=0. if cpu0[l,e] else metric[l,e]/denominator
            if mode=='bounded' and (charged+extra>.0025 or (extra>0 and metric[l,e]>.01)):continue
            charged+=extra;chosen[l,e]=True
            n=int(chosen.sum())
            if n in (8,16,32,64):
                placed=place(U,D,force=chosen)
                assert np.all(placed[chosen])
                report(f'{target}_k3_{mode}_{n}',np.where(chosen,4,U),np.where(chosen,4,D),placed)
            if n==64:break

