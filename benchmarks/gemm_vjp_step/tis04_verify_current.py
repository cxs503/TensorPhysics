"""Run bounded current-source checks; no full-solver or timing claim.

Supply three exact source files named tp_gemm.py (baseline), dg_gemm.py and
fvm_linalg.py in sources/. Run with patched TensorPhysics package on PYTHONPATH.
"""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
import torch
from tensorphysics import gemm_vjp as tp
sys.path.insert(0,str(Path.cwd()/"tests"))
from test_gemm_vjp_relaxation import physical_case,matrix,physical_reference,plain


def relative(a,b):
    return float((a-b).norm()/max(float(b.norm()),1e-30))

def blob(path):
    data=Path(path).read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()

def compare(fn, native, a,b):
    a=a.detach().requires_grad_()
    b=b.detach().requires_grad_()
    y=fn(a,b)
    ref=native(a,b)
    g=torch.randn_like(y)
    grads=torch.autograd.grad(y,(a,b),g)
    expected=torch.autograd.grad(ref,(a,b),g)
    return {"forward_rel_l2":relative(y,ref),"operand_1_vjp_rel_l2":relative(grads[0],expected[0]),"operand_2_vjp_rel_l2":relative(grads[1],expected[1])}

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument("--sources",type=Path,required=True)
args=ap.parse_args()
PINS={'tp_gemm.py': {'repository': 'TensorPhysics', 'revision': '8414ff1a70eafca33ef0356380e6981e6f735da0', 'path': 'src/tensorphysics/gemm_vjp.py', 'blob': '1c3b231010de8568c5acb3ecebd6ad710d0306db'}, 'dg_gemm.py': {'repository': 'TensorDG', 'revision': '289a7854ce43a5f9d26ecfd612b635f3959e8d08', 'path': 'tensordg/gemm.py', 'blob': '0ce876b8acfb6fb1e217c059f3ac065962f37bec'}, 'fvm_linalg.py': {'repository': 'TensorFVM', 'revision': '93f8df54c60d3ff2d1197a1d5cae1623aae6de12', 'path': 'src/tensorfvm/local_linalg.py', 'blob': '5bc1eb756e1d02ba20f1f15ba6dd975ee73e08d5'}}
for name,entry in PINS.items():
    if blob(args.sources/name)!=entry["blob"]:
        raise ValueError(f"source blob mismatch: {name}")
sys.path.insert(0,str(args.sources.resolve()))
import dg_gemm as dg
import fvm_linalg as fvm
torch.manual_seed(20261229)
torch.set_num_threads(1)
c,w,P,A,f,g=physical_case()
rows=[]
for t in (.55,.75,1.2):
    tau=torch.tensor(t,dtype=torch.float64,requires_grad=True)
    out=tp.collision_split(f,P,matrix(A,tau))
    ref=physical_reference(f,c,w,tau)
    ad,=torch.autograd.grad((out*g).sum(),tau)
    true,=torch.autograd.grad((ref*g).sum(),tau)
    fd=((physical_reference(f,c,w,t+1e-5)-physical_reference(f,c,w,t-1e-5))*g).sum()/2e-5
    rows.append({"tau":t,"forward_rel_l2":relative(out,ref),"moment_abs_max":float((P@(out-f).reshape(19,-1)).abs().max().detach()),
                 "tau_ad":float(ad),"tau_reference":float(true),"tau_fd":float(fd),"tau_fd_rel_error":relative(ad,fd)})
dg_result=compare(tp.axis_contraction,lambda x,a:dg.apply_axis(x,a,-1,backend="custom_ad"),torch.randn(5,7,9,dtype=torch.float64).transpose(0,1),torch.randn(11,9,dtype=torch.float64))
fvm_result=compare(tp.local_matrix_product,fvm.apply_local_matrix,torch.randn(6,4,7,dtype=torch.float64).transpose(1,2),torch.randn(6,3,4,dtype=torch.float64).transpose(1,2))
print(json.dumps({"kind":"bounded_cpu_operator_recheck","torch":torch.__version__,"python":platform.python_version(),"threads":torch.get_num_threads(),"dtype":"float64","seed":20261229,
                  "source_blobs":{k:blob(args.sources/k) for k in ("tp_gemm.py","dg_gemm.py","fvm_linalg.py")},"source_pins":PINS,"patched_blob":blob(tp.__file__),
                  "lbm_analytic_bgk":rows,"dg_native":dg_result,"fvm_native":fvm_result,"full_solver":False,"timing":False},indent=2,allow_nan=False))
