"""Capture MQ174 offline RGB depth on one GPU, without prompts or decisions.

PYTHONPATH=src python -B scripts/mq174_capture.py REQUESTS PIN MODEL pilot|rest NEW_DIR
Saves one array per image pair, timings, and an integrity manifest. No resume.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from mq8_data import digest, dump
from mq33_inputs import image
from mq77_policy import require

REV = "de816c8ce7168afcb231f96d501d72b869d0beda"
SNAP = "ea66f89ce5b914745f5a912c661fb833c8ae10949b100117d7f8d1e976d1a625"
SPLIT = {"pilot":range(2), "rest":range(2,18)}
ENGINE = Path(__file__).resolve().parents[1]/"src/mirrorframe/depth_3d_local.py"


def layout(requests,pin):
    require(digest(requests)==pin,"image list")
    rows = json.loads(requests.read_bytes())
    require(len(rows)==len({r["sha"] for r in rows})==18 and
            all(set(r)=={"name","sha","size"} and Path(r["name"]).name==r["name"]
                for r in rows),"request shape")
    return rows


def capture(requests,pin,model,part,out):
    import torch
    import transformers
    from PIL import ImageOps
    from mirrorframe import depth_3d_local as engine
    rows = layout(requests,pin)
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,"CUDA")
    require(Path(engine.__file__).resolve()==ENGINE and model.name==REV and
            digest(model/"symguard_snapshot.json")==SNAP,"source")
    torch.manual_seed(20270102)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    # Bound shared-device memory and pace pairs independently of their predictions.
    torch.cuda.set_per_process_memory_fraction(.18)
    torch.cuda.reset_peak_memory_stats()
    before = time.monotonic()
    net = engine.Depth3DEstimator(str(model),device="cuda")
    # The published safetensors use FP16. Run all inference in FP32.
    print("loaded",sorted({str(p.dtype) for p in net.model.parameters()}),flush=True)
    net.model.float().eval()
    require(not net.model.training and all(p.dtype==torch.float32 for p in net.model.parameters()),
            "weights or precision")
    torch.cuda.synchronize()
    env = dict(revision=REV,snapshot=SNAP,code=digest(Path(__file__)),engine=digest(ENGINE),
               torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,
               gpu=torch.cuda.get_device_name(0),transformers=transformers.__version__,
               processor=type(net.processor).__name__,precision="float32",seed=20270102,
               input_digest=pin)
    print(env,flush=True)
    out.mkdir()
    start = time.monotonic()
    times = []
    for i in SPLIT[part]:
        row = rows[i]
        im = image(row)
        views = (im,ImageOps.mirror(im))
        t0 = time.monotonic()
        pred = [net(v,[]) for v in views]
        torch.cuda.synchronize()
        seconds = time.monotonic()-t0
        z = np.stack([p["depth"] for p in pred])
        f = np.array([p["f_px"] for p in pred])
        require(z.shape==(2,*im.size[::-1]) and z.dtype==np.float32 and
                f.shape==(2,) and np.isfinite(f).all() and (f>0).all(),"depth and focal")
        np.savez(out/f"{i:03}.npz",depth=z,f=f)
        bad = int((~np.isfinite(z)|(z<=1e-4)|(z>=1e4)).sum())
        times.append(dict(i=i,seconds=seconds,boundary_pixels=bad,pixels=int(z.size)))
        print(i+1,round(seconds,3),torch.cuda.max_memory_allocated(),flush=True)
        time.sleep(max(1.,4*seconds))
    perf = dict(inference=times,warmup_s=start-before,elapsed_s=time.monotonic()-start,
                peak_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved())
    dump(out/"timings.json",perf)
    dump(out/"seal.json",dict(part=part,env=env,files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(part,len(times),"init",round(perf["warmup_s"],3),"loop",round(perf["elapsed_s"],3),
          "peak bytes",perf["peak_bytes"],"seal",digest(out/"seal.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("requests",type=Path)
    p.add_argument("pin")
    p.add_argument("model",type=Path)
    p.add_argument("part",choices=SPLIT)
    p.add_argument("out",type=Path)
    capture(**vars(p.parse_args()))
