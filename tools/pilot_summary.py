"""Summarize descriptive local paired errors. Samples are intentionally stratified, not a router estimate."""
from pathlib import Path
import json, math, numpy as np
root=Path(__file__).resolve().parents[1]/'runs'
def read(p):return json.loads(p.read_text('utf8'))
def main():
    design=read(root/'night-design/pilot.json')['layers']
    out={}
    for layer,config in design.items():
        l=int(layer)
        rows=[]
        for e in config['B']:
            p=root/f'pilot-metrics/l{l:02d}e{e:03d}.json'
            if p.exists():
                r=read(p)
                assert (r['layer'],r['expert'])==(l,e)
                if r.get('complete'):rows.append(r)
        if not rows:continue
        native='u%dd%d'%tuple(config['native'])
        control='ship_up_d%d'%config['native'][1]
        def metrics(r,key):return r['scores'][key]
        stats={}
        for key in ('shipped',control,'ship_up_d2',native,'u2d2','u2d3','u3d2','u3d3'):
            scores=[metrics(r,key) for r in rows]
            def agg(field):return sum(q[field] for q in scores)
            stats[key]=dict(median_rms=float(np.median([q['relative_rms'] for q in scores])),
                 gated_rms=math.sqrt(agg('gated_sse')/agg('gated_ref')),
                 tool_rms=math.sqrt(agg('tool_sse')/agg('tool_ref')) if agg('tool_ref') else None,
                 gated_sse=agg('gated_sse'),tool_sse=agg('tool_sse'))
        ratios=[metrics(r,'ship_up_d2')['gated_sse']/metrics(r,control)['gated_sse'] for r in rows]
        parity=[c['effective_relative_delta'] for r in rows for c in r['codec'].values() if c.get('inner_identical')]
        out[layer]=dict(n=len(rows),native=native,control=control,metrics=stats,
             dev_hits=sum(r['dev'] for r in rows),tool_hits=sum(r['tool'] for r in rows),
             max_codec_delta=max(parity,default=None),codec_checks=len(parity),
             median_power_ratio=float(np.median(ratios)),power_ratio_range=[min(ratios),max(ratios)],
             max_ratio_expert=rows[int(np.argmax(ratios))]['expert'],
             worst_rms_expert=max(rows,key=lambda r:metrics(r,'ship_up_d2')['relative_rms'])['expert'])
        print('layer',l,'n',len(rows),'relative RMS medians shipped / new same-down / down2',
          *(round(stats[k]['median_rms'],5) for k in ['shipped',control,'ship_up_d2']),
          'median gated power ratio',round(float(np.median(ratios)),3),'paired range',
          np.round([min(ratios),max(ratios)],2),'tool hits',out[layer]['tool_hits'],flush=True)
    tmp=root/'pilot-metrics/summary.tmp'
    tmp.write_bytes(json.dumps(out,indent=1,allow_nan=False).encode())
    tmp.replace(root/'pilot-metrics/summary.json')
if __name__=='__main__':main()

