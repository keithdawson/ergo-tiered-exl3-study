"""Aggregate reanalysis. Within-layer contrasts and whole-layer holdout are different targets."""
from pathlib import Path
import json,csv
import numpy as np
here=Path(__file__).resolve().parent
data=here/'data'
def read(f):
    with (data/f).open() as fp:return list(csv.DictReader(fp))
def key(d):return int(d['layer']),int(d['expert'])
w={key(d):d for d in read('weight_stats.csv')}
gram={key(d):d for d in read('gram.csv')}
z=np.load(data/'routing.npz')
mass=z['mass'].sum(2)
traffic=np.log(mass.sum(0)/mass.sum((0,2))[:,None])
v=mass/mass.sum(2,keepdims=True)
v/=v.sum(0)
breadth=-(v*np.log(v.clip(min=1e-300))).sum(0)
coverage=np.log(z['ess'])
def getval(field,record):
    l,e=key(record)
    return field[l-1,e]
def center(x,g):
    return x-(np.bincount(g,x)/np.bincount(g))[g]
def partial(x,y,t,g,L):
    # All strata contain layer. For band strata, rerun centering in each bootstrap.
    def est(ids):
        h=np.unique(g[ids],return_inverse=True)[1]
        a,b,c=[center(v[ids],h) for v in (x,y,t)]
        if c@c>0:
            a-=c*((a@c)/(c@c)); b-=c*((b@c)/(c@c))
        return (a@b)/np.sqrt((a@a)*(b@b)) if a@a and b@b else np.nan
    ids=np.arange(len(x))
    blocks=[ids[L==l] for l in np.unique(L)]
    rng=np.random.default_rng(602)
    boot=[est(np.concatenate([blocks[j] for j in draw])) for draw in rng.integers(len(blocks),size=(2000,len(blocks)))]
    return [est(ids),*np.nanquantile(boot,[.025,.975])]
def predict(x,y,t,g,L,relative):
    if relative:
        # Evaluate within-group differences only. Each group belongs to just one layer.
        x,y,t=[center(v,g) for v in (x,y,t)]
        D=np.empty((len(y),0))
    else:
        D=np.eye(max(g)+1)[g]
    yhat=np.zeros((len(y),3))
    seen=np.zeros(len(y),bool)
    for l in np.unique(L):
        train=L!=l
        test=~train
        if not relative:test&=np.isin(g,g[train])
        seen|=test
        for j,Z in enumerate([D,np.c_[D,t],np.c_[D,t,x]]):
            if Z.shape[1]:
                yhat[test,j]=Z[test]@np.linalg.lstsq(Z[train],y[train],rcond=None)[0]
    loss=((yhat[seen]-y[seen,None])**2).sum(0)
    return int(seen.sum()),(loss[1]-loss[2])/loss[0]
out=[]
def study(name,rows,y,groups,props,relative=True):
    L=np.array([key(d)[0] for d in rows])
    gg=np.unique(groups,return_inverse=True)[1]
    use=np.bincount(gg)[gg]>1
    g=np.unique(gg[use],return_inverse=True)[1]
    t=np.array([getval(traffic,d) for d in rows])[use]
    props['log_breadth']=[getval(breadth,d) for d in rows]
    if not name.startswith('older'):props['log_ess']=[getval(coverage,d) for d in rows]
    for k,raw in props.items():
        x=np.array(raw)[use]
        a=np.array(y)[use]
        assert np.isfinite(x).all() and np.isfinite(a).all()
        n,inc=predict(x,a,t,g,L[use],relative)
        coeff,lo,hi=partial(x,a,t,g,L[use])
        out.append(dict(outcome=name,feature=k,available=len(rows),included=len(a),layers=len(np.unique(L[use])),
                        r=coeff,ci_low=lo,ci_high=hi,tested=n,increment=inc))
def weights(rows,side):
    d={}
    for q in ['kurt','maxrms','rowcv','srank']:
        v=[float(w[key(x)][(side or x['side'])+'_'+q]) for x in rows]
        d[(side or 'moved')+'_'+q]=np.log(v) if q in ['srank','maxrms'] else v
    return d
moves=read('moves.csv')
for side in ['both','up','down']:
    a=[d for d in moves if side=='both' or d['side']==side]
    hi,lo=[np.array([float(d[m]) for d in a]) for m in ['Ehi','Elo']]
    g=[d['layer']+d['side']+d['move'] for d in a]
    study('older_ratio_'+side,a,np.log(lo/hi),g,weights(a,''))
    if side=='both':study('older_signed',a,lo-hi,g,weights(a,''))
for role in ['both','donor','recipient']:
    a=[d for d in read('protected.csv') if role=='both' or d['role']==role]
    # Align to log(error at lower precision / error at higher precision).
    y=[np.log(float(d['X'])/float(d['P']))*(1 if d['role']=='donor' else -1) for d in a]
    study('wave4_'+role,a,y,[d['layer']+d['move']+d['role'] for d in a],weights(a,'up')|weights(a,'down'))
for cohort in ['combined','5B','primary']:
    a=[d for d in read('measurements.csv') if d['source'].startswith('wave5') and
       (cohort=='combined' or d['source']=='wave5b_128' and (cohort=='5B' or d['primary_5B']=='1'))]
    for field in (['ratio'] if cohort=='combined' else ['ratio','eps05_over_A']):
        g=[(int(d['layer'])//16)*100+10*int(getval(z['u_v3_385'],d))+int(getval(z['d_v3_385'],d)) for d in a]
        props={'gram_'+k:np.log([float(gram[key(d)][k]) for d in a]) for k in ['eff_rank','max_mean']}
        study(cohort+('_C' if field=='ratio' else '_E'),a,[np.log(float(d[field])) for d in a],g,props,False)
with (data/'predictors.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
print('direct tests',len(out[:50]),'max abs r',max(abs(t['r']) for t in out[:50]),'best increment',max(t['increment'] for t in out[:50]))
for row in out[50:]:
    if row['feature']=='log_ess':print(row)

