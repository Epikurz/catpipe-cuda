"""Path resolution and independent climbing bands between relaxed intermediates."""
import numpy as np

from .dimer import _result_structure
from .path import _geometry, _mic


def grow(xyz, spacing, max_images):
    """Bisect overlong intervals, prioritizing the largest atomic displacement."""
    gaps = np.linalg.norm(np.diff(xyz,axis=0),axis=2).max(axis=1)
    ranked = np.argsort(-gaps,kind="stable")
    capacity = max_images - (len(xyz)-2)
    edges = sorted(int(i) for i in ranked[:capacity] if gaps[i]>spacing)
    if not edges:
        raise RuntimeError("CUDA requested a resize without an overlong interval")
    updated = np.insert(xyz,np.add(edges,1),(xyz[edges]+xyz[np.add(edges,1)])*.5,axis=0)
    return updated,dict(left_indices=edges,gaps_A=gaps[edges].tolist(),
                        before=len(xyz)-2,after=len(updated)-2)


def profile(energies, prominence):
    """Require a rise and fall of at least prominence on either side of a peak."""
    e = np.asarray(energies)
    peaks = []
    low = high = 0
    rising = False
    for i in range(1,len(e)):
        if not rising:
            if e[i]<e[low]:
                low = i
            if e[i]-e[low]>=prominence:
                high,rising = i,True
        elif e[i]>e[high]:
            high = i
        elif e[high]-e[i]>=prominence:
            # Center a flat peak without moving across a shallow dip.
            right = high
            while right+1<i and e[right+1]==e[high]:
                right += 1
            peaks.append((high+right)//2)
            low,rising = i,False
    valleys = [a+int(np.argmin(e[a:b+1])) for a,b in zip(peaks,peaks[1:])]
    return dict(peaks=peaks,valleys=valleys,prominence_eV=prominence,split="not_requested")


def split(engine, band, max_segments, valley_steps, valley_fmax, **options):
    """Split once. Never promote an unconverged or collapsed valley to an endpoint."""
    report = band.profile
    valleys = report["valleys"]
    if len(valleys)+1>max_segments:
        report["split"] = "segment_limit"
        return
    active = band.active_indices
    seeds = [band.images[i] for i in valleys]
    relaxed = engine.optimize(seeds,active_indices=active,steps=valley_steps,fmax=valley_fmax)
    report["intermediates"] = [dict(index=i,energy_eV=v.energy,steps=v.steps,
                                    converged=v.converged,fmax=v.fmax)
                               for i,v in zip(valleys,relaxed)]
    if not all(v.converged for v in relaxed):
        report["split"] = "valley_limit"
        return
    fixed = np.ones(len(band.images[0].numbers),dtype=bool)
    fixed[active] = False
    geom = _geometry(band.images[0])
    bounds = [0,*valleys,len(band.images)-1]
    ends = [band.images[0]]
    for a,v in zip(seeds,relaxed):
        pos = a.positions + _mic(v.positions-a.positions,geom)
        pos[fixed] = a.positions[fixed]
        ends.append(_result_structure(a,pos,fixed))
    ends.append(band.images[-1])
    for a,b in zip(ends,ends[1:]):
        if np.linalg.norm(_mic(a.positions-b.positions,geom),axis=1).max()<1.e-3:
            report["split"] = "collapsed_valley"
            return
    records = engine.last_neb
    for k,(lo,hi) in enumerate(zip(bounds,bounds[1:])):
        path = [ends[k],*band.images[lo+1:hi],ends[k+1]]
        if np.any(np.linalg.norm(np.diff([a.positions for a in path],axis=0),axis=(1,2))<1e-9):
            report["split"] = "collapsed_image"
            band.segments.clear()
            engine.last_neb = records
            return
        part = engine.neb(path,active_indices=active,mic=False,interpolation="auto",
                          split_peaks=False,**options)
        records.extend(dict(row,segment=k) for row in engine.last_neb)
        band.segments.append(part)
    engine.last_neb = records
    report["split"] = "completed"
    report["bounds"] = bounds


def add_adaptive_args(parser, default):
    from argparse import BooleanOptionalAction
    parser.add_argument("--dynamic",action=BooleanOptionalAction,default=default)
    parser.add_argument("--split-peaks",action=BooleanOptionalAction,default=default)
    controls = dict(refine_every=15,prominence=.05,max_segments=4,segment_steps=60,
                    valley_steps=200,valley_fmax=.02)
    for name,value in controls.items():
        parser.add_argument("--"+name.replace("_","-"),type=type(value),default=value)
    return ["dynamic","split_peaks",*controls]
