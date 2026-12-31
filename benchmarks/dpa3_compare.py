"""Compare FT2DP checkpoints on the same fixed-cell structure."""
import argparse
import gc
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from ase.io import read
from catpipe_engine import create_engine


def compare(path, frames, sizes, repeats, official, head):
    e = create_engine(path, backend="dpa3", head=head, batch_size=max(sizes), fused=False,
                      implementation="deepmd" if official else "native")
    refs = {}
    for fused in (False,True):
        if fused:
            del e
            e = create_engine(path, backend="dpa3", head=head, batch_size=max(sizes))
        for n in sizes:
            batch = frames[:n]
            out = e.calculate_batch(batch)
            if not fused:
                refs[n] = out
            de = max(abs(x.energy-y.energy) for x,y in zip(out,refs[n],strict=True))
            df = max(abs(x.forces-y.forces).max() for x,y in zip(out,refs[n],strict=True))
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(repeats):
                start = perf_counter()
                e.calculate_batch(batch)
                times.append((perf_counter()-start)*1000)
            print(path.name, "native-cuda" if fused else ("deepmd" if official else "native-torch"), "batch", n,
                  "median_ms", round(np.median(times),3),
                  "peak_allocated_MB",round(torch.cuda.max_memory_allocated()/1e6,2),
                  "max_dE",float(de),"max_dF",float(df),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("structure")
    p.add_argument("models",nargs="+",type=Path)
    p.add_argument("--sizes",type=int,nargs="+",default=[1,2,4])
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--official", action="store_true", help="Use DeepMD as reference")
    p.add_argument("--head", default="FT2DP")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--periodic", action="store_true")
    opts = p.parse_args()
    a = read(opts.structure,index=opts.index)
    if opts.periodic:
        a.pbc = True
    b = a.copy()
    b.positions[-1,0] += .05
    for model in opts.models:
        compare(model, [a,b]*max(opts.sizes),opts.sizes,opts.repeats,opts.official,opts.head)
        gc.collect()
        torch.cuda.empty_cache()
