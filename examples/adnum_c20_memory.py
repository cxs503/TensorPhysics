"""Independent Linux RSS high-water probes for one dense block tangent."""
import argparse
import json
import resource
import subprocess
import sys
from pathlib import Path
import torch
from examples.adnum_c20 import case


def probe(n, mode):
    torch.set_num_threads(1)
    s,q,v=case(4,2.)
    for _ in range(3): s.jacobian(torch.zeros(8,dtype=q.dtype),q,v,.025,backend=mode)
    s,q,v=case(n,2.)
    z=torch.zeros(2*n,dtype=q.dtype)
    before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    J=s.jacobian(z,q,v,.025,backend=mode)
    after=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(n=n,backend=mode,baseline_kib=before,peak_kib=after,
                delta_kib=after-before,output_bytes=J.numel()*J.element_size())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--probe',nargs=2);p.add_argument('--n',nargs='+',type=int,default=[64,256,512]);p.add_argument('--output',default='c20_memory.json');a=p.parse_args()
    if a.probe: print(json.dumps(probe(int(a.probe[0]),a.probe[1])))
    else:
        rows=[]
        for n in a.n:
            for mode in ('analytic','fd','ad'):
                r=json.loads(subprocess.check_output([sys.executable,'-m','examples.adnum_c20_memory','--probe',str(n),mode],text=True));rows.append(r);print(r,flush=True)
                Path(a.output).write_text(json.dumps(rows,indent=2)+'\n')
