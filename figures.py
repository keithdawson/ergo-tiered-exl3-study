"""Rebuild the publication SVGs with Python and NumPy, offline."""
from pathlib import Path
import csv,json
from html import escape
import numpy as np
root=Path(__file__).resolve().parent
data=root/'data'
out=root/'figures'
out.mkdir(exist_ok=True)
ink='#172b31';mut='#526666';a='#00736e';b='#b84920';grid='#d9dfd8'
def begin(title,description):
    global parts
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="610" viewBox="0 0 1080 610" role="img"><title>{escape(title)}</title><desc>{escape(description)}</desc><rect width="100%" height="100%" fill="#fafaf6"/><g font-family="Segoe UI,Arial,sans-serif" fill="{ink}">']
    text(58,44,'ERGO   /   EXPERT ATLAS',15,a,weight=700)
    text(56,92,title,32,weight=650)
    text(58,126,description,18,mut)
def text(x,y,s,size=16,c=ink,anchor='start',weight=400):
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>')
def line(x,y,xx,yy,c=grid,w=1):parts.append(f'<path d="M{x} {y} L{xx} {yy}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,c,r=5):parts.append(f'<circle cx="{x}" cy="{y}" fill="{c}" r="{r}" opacity=".82"/>')
def finish(name,note):
    text(58,583,note,15,mut)
    (out/(name+'.svg')).write_text('\n'.join(parts+['</g></svg>']),encoding='utf8')
def chart(ysteps,xf,yf,xlabels):
    for t,label in ysteps:
        line(100,yf(t),1012,yf(t),mut if t==0 else grid)
        text(88,yf(t)+5,label,14,mut,'end')
    for t,label in xlabels:text(xf(t),508,label,15,mut,'middle')
def key(x,s,c):
    line(x,541,x+28,541,c,4);text(x+38,546,s,16)
depth=json.loads((data/'depth.json').read_text())
begin('Language-labeled domains diverge late','Median pairwise Jensen–Shannon divergence of normalized gate mass, in nats')
x=lambda i:100+912*(i-1)/62
y=lambda v:480-630*v
chart([(i/10,f'{i/10:.1f}') for i in range(6)],x,y,[(i,'L'+str(i)) for i in [1,8,16,24,32,40,48,56,63]])
for split in ['holdout','pooled']:
    for name,c in [('languages',b),('other',a)]:
        pts=' '.join(f'{x(i+1):.2f},{y(v):.2f}' for i,v in enumerate(depth[split][name]['curve']))
        sty='stroke-width="2" stroke-dasharray="6 5" opacity=".65"' if split=='holdout' else 'stroke-width="3.5"'
        parts.append(f'<polyline fill="none" points="{pts}" stroke="{c}" {sty}/>')
key(58,'325 language pairs',b);key(322,'2,016 other pairs',a);text(608,546,'Solid = pooled  ·  Dashed = within-fit holdout')
finish('depth','3.25 router · 5.5M tokens · Cross-group pairs excluded. Pairs share domains. Dashes show a subset of the solid curve.')
begin('Coverage and calibration response','Local assistant error change at affinity ε .05 vs .01, by effective sample size (log scale)')
x=lambda t:100+912*np.log(t/3000)/np.log(50000/3000)
y=lambda v:480-(v+10)*17
chart([(i,str(i)+'%') for i in [-10,-6,-2,0,4,8]],x,y,[(i*1000,str(i)+'k') for i in [4,8,16,32]])
with (data/'measurements.csv').open() as fp:
    for row in csv.DictReader(fp):
        if row['eps05_over_A']:
            dot(x(float(row['pack_ess'])),y((float(row['eps05_over_A'])-1)*100),a if row['primary_5B']=='1' else b)
key(58,'96 primary experts',a);key(329,'32 additional specialists',b)
finish('calibration','One point per expert · Three seeds at fixed widths · Lower is better · These measurements do not estimate output KL.')
begin('The more sensitive projection changes with depth','Median local error increase × 1,000 after reducing one projection from 3 to 2 bits')
with (data/'moves.csv').open() as fp:
    moves=[r for r in csv.DictReader(fp) if r['group']=='strat' and r['move'] in ['3/3->2/3','3/3->3/2']]
for i,(lo,hi) in enumerate([(1,15),(16,31),(32,63)]):
    pair={}
    for r in moves:
        if lo<=int(r['layer'])<=hi:
            pair.setdefault((r['layer'],r['expert']),{})[r['side']]=1000*(float(r['Elo'])-float(r['Ehi']))
    u,d=np.array([[v['up'],v['down']] for v in pair.values()]).T
    t=199+119*i
    text(60,t,f'L{lo}–{hi}',21,weight=600);text(60,t+27,f'{len(u)} experts',15,mut)
    for j,(v,c) in enumerate([(np.median(u),a),(np.median(d),b)]):
        line(200,t-10+j*35,200+43*v,t-10+j*35,c,23)
        text(212+43*v,t-5+j*35,f'{v:.1f}')
    text(981,t+11,f'{np.median(u/d):.2f}×',24,anchor='end')
key(58,'Up',a);key(200,'Down',b);text(545,546,'Right column = median of matched up/down ratios')
finish('orientation','Stratified subset of the earlier BF16 probes · Each ratio compares two cuts on the same expert.')
begin('Better local fits did not guarantee lower output KL','Assistant ΔKL × 10,000 versus protected widths · Paired family 95% intervals')
x=lambda t:302+660*(t+2.5)/7
for v in range(-2,5):
    line(x(v),156,x(v),470,ink if not v else grid)
    text(x(v),500,str(v),16,mut,'middle')
for i,(n,v,l,h) in enumerate([('Cuts only',2.06,.83,4.09),('Upgrades only',-.01,-2.08,1.85),('Combined',1.33,-.38,3.59),('Same widths, new seed',.96,-.54,2.85)]):
    t=202+i*76
    text(58,t+6,n,18)
    line(x(l),t,x(h),t,a,4);dot(x(v),t,a,8);text(x(v),t-16,f'{v:+.2f}',17,ink,'middle',600)
text(302,543,'Lower error ←',17,a);text(962,543,'→ Higher error',17,b,'end')
finish('splice','Wave 4 · 758 late experts · 40.4% of the proposed byte transfer · 89 dev families · Published interval endpoints rounded.')

