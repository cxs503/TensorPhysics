"""A100 physical-workload experiment; CPU mode is correctness evidence only."""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import torch
import numpy as np
from torch import nn

PIN = "32727acf858ee68ad5d6c3f7fdebc98b1219dd08"
HASHES = {"solid3d": "d638564b5ef76f269e1578073a38ce5f706d911ff7e5e0b330b06064e7645e88",
          "sparse_core": "3e4f8509bac6569e2c1d5c788a42ca320b6e4ea0eb874644fc25e5b06ca9e7f8"}

def load_fem(root):
    modules = []
    for name, digest in HASHES.items():
        path = root / "src/tensorfem" / (name + ".py")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("TensorFEM pin mismatch: " + str(path))
        spec = importlib.util.spec_from_file_location("_a100_" + name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        modules.append(module)
    return modules

class Elasticity:
    """Unit cube, two isotropic phases (layer interface y=0.5), clamped x=0.
    E and traction nondimensionalized by reference modulus and length.
    HEX8 integration and sparse assembly/CG are upstream TensorFEM kernels.
    """
    def __init__(self, root, n, device):
        self.fem, self.sparse = load_fem(root)
        self.device = device
        self.n = n
        if n < 2 or n % 2:
            raise ValueError("even mesh n>=2 required")
        nodes, cells = self.fem.structured_hex_mesh(1., 1., 1., n, n, n)
        self.nodes, self.cells = nodes.to(device), cells.to(device)
        self.nd = 3 * len(nodes)
        self.fixed = (self.nodes[:, 0] == 0).repeat_interleave(3)
        self.free = ~self.fixed
        self.phase = self.nodes[self.cells][:, :, 1].mean(1) >= .5
        self.ed = (3*self.cells[..., None] + torch.arange(3, device=device)).reshape(-1, 24)
        # Every cell is a translated regular cube: one integrated stiffness suffices.
        one = self.nodes.new_ones(1)
        d = self.fem.elasticity_matrix_3d(one, .3*one)
        ke, _ = self.fem.hex8_stiffness(self.nodes[self.cells[:1]], d)
        self.ks, self.ds = [], []
        for mask in (~self.phase, self.phase):
            ed = self.ed[mask]
            k = self.sparse.assemble_coo(ke.expand(len(ed), -1, -1), ed, self.nd).coalesce()
            ix = k.indices()
            keep = self.free[ix[0]] & self.free[ix[1]]
            diag = (ix[0] == ix[1]) & keep
            self.ds.append(one.new_zeros(self.nd).scatter_add_(0, ix[0,diag], k.values()[diag]))
            self.ks.append(torch.sparse_coo_tensor(ix[:,keep], k.values()[keep],
                           k.shape, device=device).coalesce().to_sparse_csr())
        # Consistent nodal weights for uniform face traction (tensor-product
        # trapezoidal rule integrates bilinear face shape functions exactly).
        self.weights = ((self.nodes[:,0]==1).double()
            * torch.where((self.nodes[:,1]==0)|(self.nodes[:,1]==1), .5, 1.)
            * torch.where((self.nodes[:,2]==0)|(self.nodes[:,2]==1), .5, 1.) / n**2)

    def rhs(self, p):
        return (self.weights[:,None]*p[2:]).reshape(-1)

    def operator(self,p):
        def mv(v):
            return (p[0]*self.sparse.sparse_mv(self.ks[0],v)
                    + p[1]*self.sparse.sparse_mv(self.ks[1],v) + v*self.fixed)
        return mv

    def solve(self,p,guess=None):
        b=self.rhs(p)
        mv=self.operator(p)
        diag=p[0]*self.ds[0]+p[1]*self.ds[1]+self.fixed
        if guess is not None:
            guess=guess.double().masked_fill(self.fixed,0.)
        r=self.sparse.conjugate_gradient(mv,b,diagonal=diag,x0=guess,rtol=1e-9,maxiter=3000)
        u=r.x
        rel=float((mv(u)-b).norm()/b.norm())
        if not r.converged or not math.isfinite(rel) or rel>1e-8 or float(u[self.fixed].abs().max())!=0:
            raise RuntimeError(f"FEM gate failed: {rel}")
        return u, r.iterations, rel

    def oracle(self,p):
        model=self.fem.SolidModel(self.nodes,self.cells,
            torch.where(self.phase,p[1],p[0]),self.nodes.new_tensor(.3),
            self.rhs(p),torch.where(self.fixed)[0])
        return self.fem.solve_solid(model)

class Operator(nn.Module):
    """Coordinate-conditioned low-rank neural operator; output all displacement components."""
    def __init__(self,width):
        super().__init__()
        self.rank=width
        self.branch=nn.Sequential(nn.Linear(5,width),nn.GELU(),nn.Linear(width,width*3))
        self.trunk=nn.Sequential(nn.Linear(3,width),nn.GELU(),nn.Linear(width,width))
    def forward(self,p,xyz):
        b=self.branch(torch.cat((p[:,:2]/5., p[:,2:]*100.),dim=1)).reshape(-1,self.rank,3)
        t=self.trunk(xyz)
        return torch.einsum("nr,brc->bnc",t,b)*xyz[None,:,0,None]

def cases(count,seed,device):
    g=torch.Generator().manual_seed(seed)
    x=torch.rand((count,5),generator=g,dtype=torch.float64)
    x[:,:2]=1+4*x[:,:2]
    x[:,2:]=(.5+x[:,2:])*.01
    return x.to(device)

def train(model,opt,p,u,xyz,steps,amp):
    # All labels are accepted FEM solutions. Loss/optimizer state remain FP32.
    scale=.01
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=amp):
            pred=model(p.float(),xyz.float())
        loss=(pred.float()-u.reshape_as(pred).float()/scale).square().mean()
        loss.backward()
        opt.step()
    return loss.detach()

def synchronize(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)

def run(args,mode):
    device=torch.device(args.device)
    if device.type=="cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; refusing CPU substitution")
        if torch.cuda.device_count()!=1 or "A100" not in torch.cuda.get_device_name(device) or torch.cuda.get_device_properties(device).total_memory < 75*1024**3:
            raise RuntimeError("target must be A100 80 GB")
    mesh=Elasticity(args.fem,args.n,device)
    torch.manual_seed(args.seed)
    model=Operator(args.width).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    ps=cases(args.cases,args.seed,device)
    groups=list(ps.split(args.group))
    if len(groups)<2: raise ValueError("at least two groups required")
    amp=device.type=="cuda"
    streams=[torch.cuda.Stream(device=device) for _ in range(2)] if amp else [None,None]
    def scope(i,label):
        return torch.cuda.stream(streams[i]) if amp else nullcontext()
    def solve_group(group,warm=False):
        with scope(0,"FEM"),torch.profiler.record_function("FP64_FEM"), (torch.cuda.nvtx.range("FP64_FEM") if amp else nullcontext()):
            out=[]
            for p in group:
                guess=None
                if warm:
                    with torch.no_grad(): guess=.01*model(p[None].float(),mesh.nodes.float()).flatten()
                out.append(mesh.solve(p,guess))
            result = torch.stack([r[0] for r in out]),[r[1] for r in out],[r[2] for r in out]
            if amp: streams[0].synchronize()
            return result
    def train_group(p,u):
        with scope(1,"AI"),torch.profiler.record_function("BF16_TRAIN" if amp else "FP32_TRAIN"), (torch.cuda.nvtx.range("BF16_TRAIN") if amp else nullcontext()):
            loss=train(model,opt,p,u,mesh.nodes,args.steps,amp)
            if amp: streams[1].synchronize()
            return float(loss)
    synchronize(device)
    # Independent training-only baseline uses identical precomputed labels,
    # with data production outside its timing window.
    pre=[solve_group(p) for p in groups] if mode=="02" else None
    # Warm up actual kernels without counting them; separate seed, reset weights.
    warm_p=cases(1,args.seed+50000,device)
    warm_u=solve_group(warm_p)[0]
    train_group(warm_p,warm_u)
    torch.manual_seed(args.seed)
    model=Operator(args.width).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    synchronize(device)
    if amp: torch.cuda.reset_peak_memory_stats(device)
    start=time.perf_counter()
    results=[]; losses=[]
    parallel=mode in ("04","05","07")
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,p in enumerate(groups):
            # Training always consumes the previous fully accepted group.
            # One worker per stream; no concurrent writes to model or labels.
            if parallel and i>0:
                tr=pool.submit(train_group,groups[i-1],results[-1][0])
                sf=pool.submit(solve_group,p)
                results.append(sf.result()); losses.append(tr.result())
            else:
                if mode in ("03","06") and i>0:
                    losses.append(train_group(groups[i-1],results[-1][0]))
                results.append(pre[i] if pre is not None else solve_group(p,mode=="06" and i>0))
        if mode!="01":
            if mode=="02":
                losses=[train_group(p,r[0]) for p,r in zip(groups,results)]
            else:
                losses.append(train_group(groups[-1],results[-1][0]))
    synchronize(device)
    elapsed=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated(device) if amp else None
    if peak is not None and peak > 72*1024**3:
        raise RuntimeError("peak allocation exceeds 72 GiB budget")
    # Holdout generated ONLY after training, excluded from timed comparison.
    test_p=cases(2,args.seed+999999,device)
    refs=[mesh.solve(p) for p in test_p]
    with torch.no_grad():
        pred=.01*model(test_p.float(),mesh.nodes.float()).double().reshape(2,-1)
    truth=torch.stack([r[0] for r in refs])
    errors=((pred-truth).norm(dim=1)/truth.norm(dim=1)).tolist() if mode!="01" else None
    warm=[mesh.solve(p,x) for p,x in zip(test_p,pred)] if mode!="01" else []
    if any(float((r[0]-t).norm()/t.norm())>1e-7 for r,t in zip(warm,truth)):
        raise RuntimeError("warm-start corrected solution differs from cold reference")
    if any(not math.isfinite(v) for v in losses):
        raise RuntimeError("nonfinite training loss")
    data=torch.cat([r[0] for r in results]).detach().cpu()
    digest=hashlib.sha256(ps.cpu().numpy().tobytes()+data.numpy().tobytes()).hexdigest()
    raw=None
    if getattr(args,"save_fields",False):
        raw=args.out.with_name(f"{args.out.stem}-{mode}-g{args.group}-s{args.seed}.npz")
        raw.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(raw,parameters=ps.cpu().numpy(),displacement=data.numpy(),
                            holdout_parameters=test_p.cpu().numpy(),holdout_truth=truth.cpu().numpy(),
                            holdout_prediction=pred.cpu().numpy())
    return dict(raw_fields=raw.name if raw else None,mode=mode,device=str(device),hardware=torch.cuda.get_device_name(device) if amp else "CPU",
      torch=str(torch.__version__),fem_pin=PIN,mesh=args.n,dofs=mesh.nd,cases=args.cases,
      seed=args.seed,group=args.group,width=args.width,steps_per_group=args.steps,
      timed_solves=0 if mode=="02" else args.cases,train_steps=len(losses)*args.steps,
      elapsed_s=elapsed,peak_allocated_bytes=peak,training_precision="BF16 autocast" if amp else "FP32",
      max_relative_residual=max(v for r in results for v in r[2]),iterations=sum(sum(r[1]) for r in results),
      losses=losses,holdout_relative_l2=errors,holdout_cold_iterations=[r[1] for r in refs],
      holdout_warm_iterations=[r[1] for r in warm],holdout_corrected_error=[float((r[0]-t).norm()/t.norm()) for r,t in zip(warm,truth)],
      data_sha256=digest,gpu_pipeline_metrics=None,energy_j=None)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--fem",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--n",type=int,default=2)
    p.add_argument("--cases",type=int,default=8)
    p.add_argument("--group",type=int,default=2)
    p.add_argument("--width",type=int,default=64)
    p.add_argument("--steps",type=int,default=4)
    p.add_argument("--seed",type=int,default=1234)
    p.add_argument("--mode",choices=["01","02","03","04","05","06","07","all"],default="all")
    p.add_argument("--min-seconds",type=float,default=0)
    p.add_argument("--save-fields",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    if min(args.group,args.cases,args.width,args.steps)<=0: p.error("positive workload required")
    if args.save_fields and args.mode=="all": p.error("save fields per mode to avoid overwrite")
    modes=["01","02","03","04","05","06","07"] if args.mode=="all" else [args.mode]
    records=[]
    for mode in modes:
        if mode=="05":
            original=args.group
            # Compare each group size against its own matched serial baseline.
            # Different group sizes have different optimizer trajectories.
            for group in sorted(set([original,max(1,original//2),min(args.cases//2,original*2)])):
                args.group=group
                records.append(run(args,"03"))
                records.append(run(args,mode))
            args.group=original
        elif mode=="07":
            measured=0.
            while True:
                records.append(run(args,mode))
                measured+=records[-1]["elapsed_s"]
                if measured>=args.min_seconds: break
                args.seed+=1
        else: records.append(run(args,mode))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps({"schema":"tensor-a100-demo/1","records":records},indent=2,allow_nan=False)+"\n")
    print(args.out)

if __name__=="__main__":
    main()
