"""Average linkage within sections and minimum-sum adjacent leaf order on the tree."""
from pathlib import Path
import csv,json
import numpy as np

def cluster(indices,dist):
    def leaf(i):
        return ([i],{(i,i):(0.,[i])})
    def merge(l,r):
        x,y=l;u,v=r;paths={}
        for (a,b),(c,s) in y.items():
            for (d,e),(f,t) in v.items():
                cost=c+f+dist[b,d]
                if (a,e) not in paths or cost<paths[a,e][0]:
                    paths[a,e]=cost,s+t
                    paths[e,a]=cost,(s+t)[::-1]
        return x+u,paths
    groups=list(map(leaf,indices))
    while len(groups)>1:
        _,i,j=min((dist[np.ix_(l[0],groups[j][0])].mean(),i,j)
                  for i,l in enumerate(groups) for j in range(i+1,len(groups)))
        groups.append(merge(groups.pop(j),groups.pop(i)))
    return min(groups[0][1].values())[1]

def arrange(z,pairs):
    D=z['domains'].tolist()
    dist=np.zeros((90,90));dist[np.triu_indices(90,1)]=pairs.mean(1,dtype=float)
    dist+=dist.T
    section=['Languages' if 'lang_' in d else 'Priority' if z['keep'][i] else 'Contrast' for i,d in enumerate(D)]
    groups=[]
    for k in ['Priority','Contrast','Languages']:
        ids=[i for i,v in enumerate(section) if v==k]
        order=cluster(ids,dist)
        def mean(idx):return float(np.mean([dist[a,b] for a,b in zip(idx,idx[1:])]))
        groups.append(dict(name=k,ids=order,adjacent=mean(order),original=mean(ids)))
    return groups
if __name__=='__main__':
    data=Path(__file__).parent/'data'
    z=np.load(data/'routing.npz')
    g=arrange(z,np.load(data/'pairs.npz')['js'])
    for s in g:print(s['name'],round(s['adjacent'],4),round(s['original'],4),', '.join(z['domains'][s['ids']]))

