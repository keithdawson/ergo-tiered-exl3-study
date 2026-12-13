"""BF16 pilot. Paired local output tests using unperturbed EXL3-prefix inputs and fixed gate weights."""
import argparse,sys,json,os,time,hashlib,math
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import load_file
from pilot_codec import encode,DEV,reconstruct,torch,q
from torch.nn.functional import rms_norm,relu
import numpy as np
root=Path(__file__).resolve().parents[1]
pack=next((root/'models').glob('Ergo*'))
fit=Path(os.environ.get('ERGO_PILOT_CAPTURE', './scratch/ergo-pilot-capture'))
store=Path(os.environ.get('ERGO_PILOT_STORE', './scratch/ergo-pilot-192'))
dev=root/'runs/depth-a'
out=root/'runs/pilot-metrics'
def read(p):return json.loads(p.read_text('utf8'))
def write(p,o):
    tmp=p.with_suffix('.partial')
    tmp.write_bytes(json.dumps(o,allow_nan=False,indent=1).encode());os.replace(tmp,p)
def examples(folder,l,n):
    files=sorted(folder.glob(f'input-{l:02d}-*.safetensors'))
    assert files
    samples=[load_file(str(f)) for f in files]
    x,idx,w=[torch.cat([s[k] for s in samples]) for k in ['x','idx','w']]
    assert x.shape==(n,8192) and idx.shape==w.shape==(n,8)
    return x,idx,w
def gather(data,e):
    x,i,w=data
    pos,slot=torch.where(i==e)
    return x[pos].to(DEV), w[pos,slot].float().to(DEV),pos
def background(x):
    g=torch.Generator().manual_seed(174)
    ids=torch.randperm(len(x),generator=g)[:16384]
    sample=x[ids].to(DEV)
    H=torch.zeros(8192,8192,device=DEV)
    for t in x.split(8192):
        y=t.to(DEV).float()
        H.addmm_(y.T,y)
    return sample,H.div_(len(x))
def base_expert(l,e):
    with safe_open(str(pack/f'layer-{l:03d}.safetensors'),framework='pt',device='cuda:0') as f:
        pre=f'layers.{l}.feed_forward.'
        def matrix(key):
            name=pre+key+f'.{e}.'
            assert name+'mul1' in f.keys()
            return reconstruct(*(f.get_tensor(name+s) for s in ['trellis','suh','svh']))
        return matrix('up_proj'),matrix('down_proj'),f.get_tensor(pre+'expert_output_norm.scale')[e].clone()
def metrics(pred,truth,weights,strict):
    delta=(pred.float()-truth.float()).square().mean(-1).double()
    denom=truth.float().square().mean(-1).double()
    power=weights.double().square()
    return dict(relative_rms=math.sqrt(float(delta.sum()/denom.sum().clamp_min(1e-25))),
                gated_sse=float((delta*power).sum()),gated_ref=float((denom*power).sum()),
                tool_sse=float((delta*power)[strict].sum()),tool_ref=float((denom*power)[strict].sum()))
@torch.inference_mode()
def run(l,first,only,export=False):
    meta=read(root/'runs/night-design/pilot.json')['layers'][str(l)]
    uk,dk=meta['native']
    panel=read(dev/'design.json')
    assert read(fit/'progress.json')['layer']>=l and read(dev/'progress.json')['layer']>=l
    train=examples(fit,l,read(fit/'design.json')['tokens'])
    test=examples(dev,l,panel['N'])
    tool=torch.from_numpy(np.load(dev/'tool.npy'))
    assert len(tool)==len(test[0])
    xp,hs=background(train[0])
    manifest={m['file']:m['sha256'] for m in map(json.loads,(store/'manifest.jsonl').read_text().splitlines())}
    entries=sorted(meta['B'],key=lambda e: -meta['selection'][str(e)]['tool_count'])
    if first:entries=entries[:first]
    for e in entries:
        dest=out/f'l{l:02d}e{e:03d}.json'
        if dest.exists() and read(dest).get('complete'):continue
        t=time.monotonic()
        print('start',l,e,flush=True)
        file=f'layer-{l:02d}/expert-{e:03d}.safetensors'
        assert hashlib.sha256((store/file).read_bytes()).hexdigest()==manifest[file]
        raw=load_file(str(store/file),device='cuda:0')
        u0,d0,scale=base_expert(l,e)
        ub,db=raw['up_proj'],raw['down_proj']
        assert torch.equal(scale.float(),raw['expert_output_norm.scale'].float())
        xc,wc,_=gather(train,e);x,w,ix=gather(test,e); strict=tool[ix].to(DEV)
        assert len(x)>0 and len(xc)>0
        def act(x,u):return relu(x@u).square_()
        def pred(u,d):
            return (rms_norm((act(x,u)@d).float(),(8192,),eps=1e-12)*scale).bfloat16()
        y=pred(ub,db)
        result=dict(layer=l,expert=e,native=[uk,dk],fit=len(xc),dev=len(x),tool=int(strict.sum()),
            tag=meta['selection'][str(e)]['tag'],scores={},codec={})
        def score(name,u,d):
            result['scores'][name]=metrics(pred(u,d),y,w,strict)
        score('shipped',u0,d0)
        total=float(wc.sum())
        def down(u,k,tag):
            H=torch.zeros(4096,4096,device=DEV)
            for xx,ww in zip(xc.split(4096),wc.split(4096)):
                a=act(xx,u).float()
                H.addmm_((a*ww[:,None]).T,a)
            for p in xp.split(4096):
                a=act(p,u).float()
                H.addmm_(a.T,a,alpha=.01*total/len(xp))
            target=out/f'l{l:02d}e{e:03d}d{k}.safetensors' if export else None
            d,info=encode(db,H,1.01*total,k,'down',l,verify=(e==entries[0]),export=target)
            result['codec'][tag]=info
            return d
        # Isolate down precision, always keeping shipped up unchanged in this pair.
        for k in [dk,2]:
            tag=f'ship_up_d{k}'
            score(tag,u0,down(u0,k,tag))
        write(dest,result)
        if not only:
            for ku in sorted(set((uk,2,3))):
                H=hs.mul(.01*total/len(train[0]))
                for xx,ww in zip(xc.split(4096),wc.split(4096)):
                    a=xx.float()
                    H.addmm_((a*ww[:,None]).T,a,alpha=1/len(train[0]))
                u,info=encode(ub,H,1,ku,'up',l,verify=(e==entries[0]))
                result['codec'][f'up{ku}']=info
                del H
                for kd in sorted(set(([dk] if ku==uk else [])+([2,3] if ku in (2,3) else []))):
                    tag=f'u{ku}d{kd}'
                    score(tag,u,down(u,kd,tag))
            result['complete']=True
        result['seconds']=time.monotonic()-t
        write(dest,result)
        print('done',l,e,'seconds',round(result['seconds'],2),{k:round(v['relative_rms'],5) for k,v in result['scores'].items()},flush=True)
        torch.cuda.empty_cache()
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--layers',default='1,3,4,5,7,16,19,35,39,40,60,63')
    ap.add_argument('--first',type=int,default=0)
    ap.add_argument('--down-only',action='store_true')
    ap.add_argument('--export-down',action='store_true')
    args=ap.parse_args()
    if args.export_down:
        out=root/'runs/splice-matrices'
        args.down_only=True
    elif args.down_only:
        out=root/'runs/down-controls'
    torch.cuda.set_per_process_memory_fraction(.80)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(6)
    out.mkdir(exist_ok=True)
    for l in map(int,args.layers.split(',')):run(l,args.first,args.down_only,args.export_down)

