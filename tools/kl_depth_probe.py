"""Paired synthetic routed-branch perturbations. Fit-only, frozen Ergo EXL3 baseline."""
from pathlib import Path
import os,sys,json,time,hashlib,argparse,random
import numpy as np
import torch
from safetensors.torch import save_file,safe_open
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/ergo_pipeline_v2'))
import route_long as runner
from route_long import rp,SmallCache,process_chunks,save
from transformers import AutoConfig
from transformers.models.ergo.modeling_ergo import ErgoRMSNorm
pack=ROOT/'models/Ergo-EXL3-3.25bpw-HawkBearPig'
fit=ROOT/'ergo_calib_corpus/v2/fit'
PILOT=[1,3,4,5,7,16,19,35,39,40,60,63]
def scales(l):
    return {'baseline':0.,'repeat':0.,'uniform':1.,'half':.5,
        'half_q1':.5 if l<=15 else 1.,'half_q2':.5 if 16<=l<=31 else 1.,
        'half_q3':.5 if 32<=l<=47 else 1.,'half_q4':.5 if l>=48 else 1.,
        'half_global':.5 if (l+1)%4==0 else 1.,'half_sliding':1. if (l+1)%4==0 else .5,
        'half_first4':.5 if l<=4 else 1.,'half_sliding_matched':.5 if (l+1)%4==1 else 1.}
def selection():
    rng=random.Random(140619)
    tok=Tokenizer.from_file(str(pack/'tokenizer.json'))
    rows=[]
    for d,count in dict(agentic_coding=7,agentic_tool_use=9,ghidra=3,rea=4,hdl=2,embedded=2,codex=4,omp=4,protected_formats=3).items():
        candidates=[json.loads(line) for line in (fit/'data'/f'{d}.jsonl').open(encoding='utf8')]
        candidates=[x for x in candidates if x['format']=='chat']
        rng.shuffle(candidates)
        if d.startswith('agentic_'):
            # Cover long turns and tool spans. These rows are a diagnostic panel, not a prevalence estimate.
            candidates.sort(key=lambda x:(x['tokens']>=6100,x['text'].count('<ctrl3>')),reverse=True)
        assert len(candidates)>=count
        for x in candidates[:count]:
            ids=tok.encode(x['text'],add_special_tokens=False).ids
            assert len(ids)==x['tokens']
            text=x['text']
            # Start each label at the first predicted token AFTER Assistant<ctrl0>.
            starts=[]; ptr=0
            for turn in text.split('<ctrl100>'):
                role=turn.strip().split('<ctrl0>')[0]
                if role:starts.append(role)
            mask=np.zeros(len(ids),dtype=np.uint8)
            ass=tool=False
            for i,v in enumerate(ids):
                if v==tok.token_to_id('<ctrl0>'):
                    ass=starts[ptr]=='Assistant';ptr+=1
                    continue
                if v==tok.token_to_id('<ctrl3>'):tool=True
                if ass:mask[i]=2 if tool else 1
                if v==tok.token_to_id('<ctrl4>'):tool=False
                if v==tok.token_to_id('<ctrl100>'):ass=False
            assert ptr==len(starts) and not tool and mask.max()>0
            rows.append(dict(id=x['id'],domain=d,ids=ids,length=len(ids),flags=mask,group=x['split_group']))
    rows.sort(key=lambda x:-x['length'])
    a=0
    for r in rows:r['offset']=a;a+=r['length']
    return rows,a
def layout(panel,profiles):
    rows=[]; n=0
    for k in profiles:
        for i,r in enumerate(panel):
            rows.append(dict(r,profile=k,ri=i,offset=n))
            n+=r['length']
    return rows,n
def save_tensor(path,obj):
    part=path.with_suffix('.part')
    save_file(obj,str(part));os.replace(part,path)

@torch.no_grad()
def forward(out,paths,rows,n,profiles,cfg,amp,seed,stop,chunk,capture):
    plans=rp.plan_chunks(rows,chunk,8192)
    # The upstream batching algorithm assumes nonincreasing length. Never cross profile boundaries.
    for p in plans:
        p['batches']=[[i] for i in p['rows']]
    meta=out/'progress.json'
    done=json.loads(meta.read_text()) if meta.exists() else {'layer':-1,'chunks_done':[]}
    if done['layer']==63:return
    if done.get('embedded') and any(not p.exists() or p.stat().st_size!=n*32768 for p in paths):
        raise RuntimeError('wrong state')
    states=[rp.StateFile(p,n,max(x['z']-x['a'] for x in plans)) for p in paths]
    if not done.get('embedded'):
        off,dt,shape=rp.tensor_region(pack/'top.safetensors','tok_embeddings.weight')
        assert dt=='F32'
        emb=np.memmap(pack/'top.safetensors',dtype=np.float32,mode='r',offset=off,shape=tuple(shape))
        for i,p in enumerate(plans):
            uniq,inv=np.unique(np.concatenate([rows[j]['ids'] for j in p['rows']]),return_inverse=True)
            states[0].write_host(p['a'],emb[uniq][inv])
            rp.log('embed',i+1,len(plans))
        states[0].sync();del emb
        done['embedded']=True;save(meta,done)
    masks=SmallCache(cfg)
    routed=rp.routed_experts
    for l in range(done['layer']+1,stop+1):
        t=time.monotonic()
        layer=rp.Layer(cfg,l,pack/f'layer-{l:03d}.safetensors')
        gains=scales(l)
        def compute(i,p,h):
            rp.attention_half(layer,masks,h,rows,p,p['a'])
            def perturb(L,x,idx,w):
                if capture and l in PILOT:
                    stop0=sum(rows[j]['length'] for j in p['rows'] if rows[j]['profile']=='baseline')
                    if stop0:
                        save_tensor(out/f'input-{l:02d}-{i:02d}.safetensors',dict(x=x[:stop0].cpu(),idx=idx[:stop0].byte().cpu(),w=w[:stop0].float().cpu()))
                y=routed(L,x,idx,w)
                for j in p['rows']:
                    row=rows[j];gain=gains[row['profile']]
                    if not gain:continue
                    a=row['offset']-p['a']
                    view=y[a:a+row['length']]
                    g=torch.Generator(device=rp.DEV).manual_seed(seed+10000*l+row['ri'])
                    for part in view.split(1024):
                        yf=part.float()
                        noise=torch.randn(yf.shape,device=rp.DEV,generator=g)
                        noise.mul_((amp*gain)*torch.linalg.vector_norm(yf,dim=1,keepdim=True)/torch.linalg.vector_norm(noise,dim=1,keepdim=True).clamp_min(1e-12))
                        part.copy_(yf.add_(noise))
                return y
            rp.routed_experts=perturb
            try:rp.ffn_half(layer,h)
            finally:rp.routed_experts=routed
            if not torch.isfinite(h).all():raise RuntimeError((l,i))
        def commit(i):
            done['chunks_done'].append(i)
            save(meta,done)
            rp.log('layer',l,'chunk',i+1,len(plans),'elapsed',round(time.monotonic()-t,1))
        wait=process_chunks(plans,done['chunks_done'],states[l%2],states[(l+1)%2],compute,[],commit,release=torch.cuda.empty_cache)
        done.update(layer=l,chunks_done=[]);save(meta,done)
        rp.log('finished layer',l,'seconds',round(time.monotonic()-t,2),'peak',round(torch.cuda.max_memory_allocated()/2**30,2),'GiB')
        del layer;masks.cache.clear();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    for s in states:s.f.close()

@torch.no_grad()
def score(path,out,panel,N,profiles):
    with safe_open(str(pack/'top.safetensors'),framework='pt',device='cuda:0') as f:
        norm=ErgoRMSNorm(8192,eps=1e-12).to(rp.DEV)
        norm.weight.data=f.get_tensor('norm.weight')
        head=rp.reconstruct(f.get_tensor('output.trellis'),f.get_tensor('output.suh'),f.get_tensor('output.svh'),dtype=torch.bfloat16,col_chunk=8192)
    state=np.memmap(path,dtype=np.float32,mode='c',shape=(len(profiles),N,8192))
    metrics=np.zeros((len(panel),len(profiles),4,3,5),dtype='float64')
    for j,r in enumerate(panel):
        a=r['offset'];z=a+r['length']-1
        # Predictor at position t scores the target at t+1. Buckets use 1-based target positions.
        flags=r['flags'][1:]
        targets=np.array(r['ids'][1:])
        sel=np.flatnonzero(flags)
        pos=np.searchsorted([512,2048,4096],sel+2)
        for h0 in range(0,len(sel),384):
            q=sel[h0:h0+384]
            labels=torch.as_tensor(targets[q],device=rp.DEV)
            for b,name in enumerate(profiles):
                x=torch.from_numpy(state[b,a+q]).to(rp.DEV)
                logits=torch.mm(norm(x).bfloat16(),head,out_dtype=torch.float32)
                logp=logits.log_softmax(-1)
                pred=logp.argmax(1)
                del logits
                if b==0:
                    ref=logp
                    prob=ref.exp()
                    truth=pred
                kl=((ref-logp)*prob).sum(-1)
                stats=torch.stack([torch.ones_like(kl),kl,(truth!=pred).float(),-logp.gather(1,labels[:,None]).flatten(),(pred==labels).float()],dim=1).cpu().numpy()
                assert np.isfinite(stats).all()
                np.add.at(metrics[j,b],(pos[h0:h0+len(q)],flags[q]),stats)
                del logp
        rp.log('scored',j+1,len(panel))
    np.save(out/'metrics.npy',metrics)
    summary={}
    for b,name in enumerate(profiles):
        summary[name]={}
        for group,m in [('assistant',metrics[:,b]),('tool',metrics[:,b,:,[2],:]),('non_tool',metrics[:,b,:,[1],:])]:
            vec=m.reshape(-1,5).sum(0)
            summary[name][group]=dict(tokens=int(vec[0]),kl=vec[1]/vec[0],disagree=vec[2]/vec[0],nll=vec[3]/vec[0],accuracy=vec[4]/vec[0]) if vec[0] else {}
    save(out/'scores.json',summary)
    rp.log('completed',out)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--name',default='depth-a')
    ap.add_argument('--seed',type=int,default=271828)
    ap.add_argument('--amp',type=float,default=.04)
    ap.add_argument('--stop',type=int,default=63)
    ap.add_argument('--chunk',type=int,default=65536)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--plan',action='store_true')
    ap.add_argument('--no-capture',action='store_true')
    args=ap.parse_args()
    panel,N=selection();profiles=list(scales(1))
    if args.smoke:
        panel=panel[:1];N=panel[0]['length'];profiles=profiles[:4]
    rows,n=layout(panel,profiles)
    meta=dict(panel=[{k:r[k] for k in ('id','domain','length','group')}|dict(tools=int((r['flags']==2).sum()),assistant=int((r['flags']>0).sum())) for r in panel],profiles=profiles,N=N,n=n,amp=args.amp,seed=args.seed,chunk=args.chunk,capture=not args.no_capture)
    rp.log('rows',len(panel),'tokens',N,'streams',len(profiles),'total',n,'assistant',sum(r['assistant'] for r in meta['panel']),'tools',sum(r['tools'] for r in meta['panel']))
    if args.plan:return
    out=ROOT/'runs'/args.name;out.mkdir(exist_ok=True)
    paths=[Path(os.environ.get('ERGO_STATE_DIR', './scratch/route-state'))/(args.name+'.'+x) for x in 'ab']
    marker=out/'design.json'
    if marker.exists():
        if json.loads(marker.read_text())!=meta:raise ValueError('design mismatch')
    else:
        if any(p.exists() for p in paths):raise ValueError('existing state')
        save(marker,meta)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.8)
    cfg=AutoConfig.from_pretrained(str(pack));cfg._attn_implementation='sdpa'
    forward(out,paths,rows,n,profiles,cfg,args.amp,args.seed,args.stop,args.chunk,not args.no_capture)
    if args.stop==63 or args.smoke:
        score(paths[(args.stop+1)%2],out,panel,N,profiles)
if __name__=='__main__':main()

