"""Render local and simulated metrics in separate panels from validated pilot outputs."""
from pathlib import Path
import json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
root=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader((root/'runs/pilot-metrics/layers.csv').open()))
ep=json.loads((root/'runs/ep4-replay/replay.json').read_text())
placement=json.loads((root/'runs/night-design/limited-cpu.json').read_text())
ink='#183149'; muted='#486475'; blue='#1f6499'; orange='#ba501a';green='#067262'
fig=plt.figure(figsize=(12,8.8))
fig.text(.06,.94,'Ergo  /  Where does the extra bit help?',fontsize=21,weight='bold',color=ink)
fig.text(.06,.902,'Measured on 192 sampled experts across 12 layers. Each pair uses the same five bits in total.',fontsize=12,color=muted)
ax=fig.add_axes([.09,.565,.84,.24]);x=np.arange(len(rows))
def style(ax):
    for sp in ax.spines.values():sp.set_visible(False)
    ax.tick_params(length=0,pad=6,labelsize=10,colors=muted)
    ax.grid(axis='y',color='#dce3e7');ax.set_axisbelow(True)
style(ax)
for idx,(key,label,color) in enumerate([('gated_23','2-bit up, 3-bit down',green),('gated_32','3-bit up, 2-bit down',orange)]):
    ax.bar(x+(-.18 if idx==0 else .18),[float(r[key]) for r in rows],width=.36,label=label,color=color)
ax.set_xticks(x,['L'+r['layer'] for r in rows]);ax.set_ylim(0,.16)
ax.set_yticks([0,.04,.08,.12,.16]);ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.legend(loc='upper right',bbox_to_anchor=(1.01,1.23),frameon=False,ncol=2)
fig.text(.06,.838,'Local output error  ·  lower is better',color=ink,weight='bold',size=13)
fig.text(.06,.485,'Gate-weighted RMS error relative to BF16 expert outputs. Layers are shown at equal spacing. No model-level KL is implied.',size=10,color=muted)
fig.text(.06,.405,'EP4 simulation  /  CPU placement matters most at high concurrency',color=ink,weight='bold',size=16)
fig.text(.06,.367,'Estimated CPU delay beyond GPU reads per layer, eight sessions × nine positions. Lower is better.',size=11,color=muted)
for i,cap in enumerate((72,76)):
    a=fig.add_axes([.09+.455*i,.126,.375,.159]);style(a)
    for j,(policy,col) in enumerate([('density',blue),('minimax',green)]):
        y=[ep[b][f'anti_{cap}_{policy}_C8T9_stall']['mean'] for b in ['2.75','2.82','2.9']]
        bars=a.bar(np.arange(3)+.36*(j-.5),y,width=.36,color=col,label=['By hits per byte','Layer-balanced'][j])
        a.bar_label(bars,labels=['<0.1' if v<.1 else f'{v:.1f}' for v in y],padding=3,color=ink,size=9)
    a.set_xticks(range(3),['2.75 bpw','2.82 bpw','2.90 bpw']);a.set_yticks([0,60,120,180],['0','60','120','180 µs'])
    a.set_title(f'{cap} GiB of routed weights per GPU',color=ink,pad=10,size=12)
    a.set_ylim(0,205)
    if i:a.legend(loc='upper left',frameon=False,fontsize=9)
fig.text(.06,.044,'Model assumptions: 900 GB/s CPU and 1,500 GB/s per GPU. Static placement, ideal overlap, unique expert bytes only.',color=muted,size=10)
fig.savefig(root/'docs/ergo-pilot.png',dpi=155)

