"""EXL3 mul1 LDLQ via 1.6.8. Run in the isolated quantization venv."""
import sys,time,math
from pathlib import Path
import torch
from exllamav3.modules.quant.exl3_lib import quantize as q
from exllamav3.modules.quant.exl3 import LinearEXL3
sys.path.insert(0,str(Path(__file__).parent/'ergo_pipeline_v2'))
from exl3_mul1 import reconstruct,decode_tiles
DEV=torch.device('cuda:0')
q.NO_SWAP=True
def encode(W,H,count,k,key,seed,verify=False,export=None):
    args=dict(seed=seed,K=int(k),devices=[DEV],device_ratios=None,apply_out_scales=None,
              debug_dir='runs/codec-debug',key=key,mul1=True,scaled_hessian=True)
    # Clone H defensively: exl3_lib.finalize_capture_H mutates H in-place (damping, sign flips, Hadamard).
    h=dict(H=H.clone(),count=count,finalized=False,num_total=0,first_key=key,inf_nan=torch.zeros(2,dtype=torch.long,device=DEV),device=DEV)
    _,err,obj=q.quantize_exl3(W.float().clone(),h,args,False)
    assert not args['q_fallback'] and int(obj['mul1'].item())&0xffffffff==0x83dcd12d and 'mcg' not in obj
    result=reconstruct(obj['trellis'],obj['suh'],obj['svh'],dtype=torch.float32)
    info=dict(bits=k,error=float(err))
    assert torch.isfinite(result).all() and math.isfinite(info['error'])
    if verify:
        native=LinearEXL3(None,*W.shape,suh=obj['suh'],svh=obj['svh'],trellis=obj['trellis'],mul1=obj['mul1'],out_dtype=torch.half)
        inner=decode_tiles(obj['trellis'])
        assert torch.equal(inner,native.get_inner_weight_tensor().float()),'inner trellis mismatch'
        exact=native.get_weight_tensor().float()
        ratio=float((result-exact).norm()/exact.norm())
        assert ratio<.003,ratio
        info.update(inner_identical=True,effective_relative_delta=ratio)
    if export is not None:
        from safetensors.torch import save_file
        tmp=export.with_suffix('.tmp')
        save_file({name:t.cpu().contiguous() for name,t in obj.items()},str(tmp))
        tmp.replace(export)
    return result.bfloat16(),info
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.063)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(173)
    with torch.inference_mode():
        x=torch.randn(768,512,device=DEV)
        W=torch.randn(512,512,device=DEV)*.02
        for k in (4,3,2):
            q.get_temp_buffers.cache_clear();torch.cuda.empty_cache()
            print('testing',k,flush=True)
            V,info=encode(W,x.T@x,len(x),k,'test',5,True)
            print(info,torch.cuda.max_memory_allocated()/2**20,flush=True)

