"""Byte matched CPU exceptions. Each exception replaces one 3/3 pair with 4/4.
CPU-only promoted exceptions are bounded separately from regular cold offload."""
import numpy as np
import json
import pilot_placement as p

def opt(target,step=16,max_bits=3):
    return p.pl.solve_dual_bucket_dp(target,p.score,p.score,p.lw,p.up,p.dn,max_bits=max_bits,step_experts=step)[:2]
def experiment(target):
    prefix=f'{target:.2f}'
    U,D=opt(target,max_bits=4)
    p.report(prefix+'_K4',U,D,p.place(U,D))
    U,D=opt(target,step=256)
    p.report(prefix+'_single',U,D,p.place(U,D))
    for budget in (0,8,16,32,64):
        # 16 experts with +2 bits across each pair add 128 MiB of trellis.
        U,D=opt(target-budget/128/126)
        init=p.place(U,D)
        cand=np.full_like(U,4)
        gain=(p.power(U,D)-p.power(cand,cand))*p.score
        permitted=(U==3)&(D==3)&~p.low
        for mode in (['base'] if not budget else ['impact','already','limited']):
            mask=np.zeros_like(init)
            if budget:
                eligible=permitted&init if mode=='already' else permitted
                fee=0.
                for i in np.where(eligible,gain,-1).ravel().argsort(kind='stable')[::-1]:
                    l,e=divmod(i,256)
                    if not eligible[l,e]:break
                    if mask[l].sum()>=2:continue
                    extra=0 if init[l,e] else p.dispatch[l,e]/63
                    if mode=='limited' and (fee+extra>.0025 or extra*63>.01):continue
                    fee+=extra;mask[l,e]=True
                    if mask.sum()==budget:break
                if mask.sum()!=budget:
                    print('infeasible',prefix,mode,budget,mask.sum());continue
            cpu=p.place(U,D,force=mask)
            name=f'{prefix}_{mode}_{budget}'
            p.report(name,np.where(mask,4,U),np.where(mask,4,D),cpu)
            p.rows[name]['exceptions']=(np.argwhere(mask)+[1,0]).tolist()
            assert p.rows[name]['routed_gib']==p.rows[prefix+'_K4']['routed_gib']
            assert p.rows[name]['k4gpu']==0
for bpw in (2.50,2.75,2.90):experiment(bpw)
p.replay('limited-cpu.json')

