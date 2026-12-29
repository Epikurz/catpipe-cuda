"""Minima hopping with an invariant adsorbate graph and mobile adsorption sites."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import shutil

import numpy as np
import torch

from .constraints import _indices, height_limit, selection
from .native import _compile, _Graph, check, libraries
from .relax import _ptrs, _queue_predictor
from .slow_growth import ACC, KB


@dataclass
class Minimum:
    positions: np.ndarray
    energy: float
    fmax: float


@dataclass
class HoppingResult:
    minima: list[Minimum]
    history: list[dict]
    bonds: list[tuple[int, int]]
    pairs: np.ndarray
    bounds: np.ndarray
    distances: np.ndarray
    fixed: np.ndarray
    native_seconds: float

    @property
    def best(self):
        return min(self.minima, key=lambda m: m.energy)


def _topology(atoms, group, bond_min, bond_max, hh_max):
    """Bound every pair in the supplied set, including inter-fragment nonedges."""
    from ase.data import covalent_radii
    from ase.geometry import find_mic
    group = np.sort(_indices(group, len(atoms), "adsorbate indices"))
    if len(group)<2:
        raise ValueError("Select at least two adsorbate atoms")
    left,right = np.triu_indices(len(group),1)
    i,j = group[left],group[right]
    pairs = np.column_stack((i,j))
    radii = covalent_radii[atoms.numbers]
    total = radii[i]+radii[j]
    lower,upper = bond_min*total,bond_max*total
    if hh_max is not None:
        upper[(atoms.numbers[i]==1)&(atoms.numbers[j]==1)] = hh_max
    d = find_mic(atoms.positions[i]-atoms.positions[j], atoms.cell, atoms.pbc)[1]
    if (not np.isfinite([lower,upper,d]).all() or np.any(lower<=0)
            or np.any(upper<=lower) or np.any(d<lower)):
        raise ValueError("Invalid cutoffs or overlapping adsorbate atoms")
    bonded = d<=upper
    # Leave a small margin on the nonbonded side of the inclusive cutoff.
    low = np.where(bonded,lower,upper+np.minimum(1.e-6,(d-upper)*.5))
    bounds = np.column_stack((low,np.where(bonded,upper,np.inf)))
    return pairs,bounds,[tuple(map(int,p)) for p in pairs[bonded]]


def _box(atoms):
    from ase.geometry import minkowski_reduce
    pbc = np.broadcast_to(atoms.pbc,(3,))
    cell = np.asarray(atoms.cell)
    if not np.isfinite(cell).all() or abs(np.linalg.det(cell))<1.e-9:
        raise ValueError("Expected a full cell")
    basis = np.asarray(minkowski_reduce(cell,pbc)[0])
    shifts = [v for v in product(*[(-1,0,1) if b else (0,) for b in pbc]) if any(v)]
    return np.vstack((basis,np.linalg.inv(basis).T*pbc[:,None],
                      np.array(shifts).reshape(-1,3)@basis))


def _same(atoms, group, fixed, x, y, tolerance):
    """Keep the slab registered. Permit permutations within each adsorbate element."""
    from ase.geometry import find_mic
    from scipy.optimize import linear_sum_assignment
    slab = ~fixed
    slab[group] = False
    if slab.any() and np.any(find_mic(x[slab]-y[slab],atoms.cell,atoms.pbc)[1]>tolerance):
        return False
    for z in np.unique(atoms.numbers[group]):
        ids = group[atoms.numbers[group]==z]
        delta = x[ids,None,:]-y[None,ids,:]
        dist = find_mic(delta.reshape(-1,3),atoms.cell,atoms.pbc)[1].reshape(len(ids),-1)
        bad = dist>tolerance
        if bad[linear_sum_assignment(bad)].any():
            return False
    return True


@lru_cache(None)
def _library(cap):
    lib = _compile("hopping.cu",["-Xcompiler=-fPIC",f"-arch=sm_{cap[0]}{cap[1]}"],
                   shutil.which("nvcc"))
    lib.hop_step.argtypes = [ct.c_void_p]+[ct.c_int]*8+[ct.c_double]*2+[ct.c_void_p]*12
    return lib


_STATE = np.dtype([(key,'i4') for key in
                   'phase md relax minima falling positive collisions backtracks'.split()]+
                  [(key,'f8') for key in 'last step alpha energy fmax'.split()])


@torch.inference_mode(False)
@torch.enable_grad()
def minima_hopping(engine, atoms, *, group, hops=10, walkers=1, seed=42, temperature=1000.,
                   max_temperature=5000., surface_temperature=None,
                   energy_window=.5, dt=.25, md_min_steps=80,
                   md_minima=2, md_steps=600, opt_steps=500, fmax=.03, tolerance=.25,
                   bond_min=.78, bond_max=1.15, hh_max=1.05, fixed_indices=(),
                   active_indices=None, fix_below=None, fix_mode=None, callback=None, restart=None, initial_positions=None):
    """Independent adaptive searches. Python accepts/rejects once per hop, never per MD step.

    initial_positions optionally supplies (walkers, atoms, 3) Cartesian starts
    with the reference atom order, fixed layer and adsorbate connectivity.
    """
    from ase.geometry import find_mic
    n = len(atoms)
    ints = [hops,walkers,md_minima,md_steps,opt_steps]
    positive = [temperature,max_temperature,energy_window,dt,fmax,tolerance,bond_min,bond_max]
    if (not 1<=n<=1024 or not all(type(v) is int and 0<v<10**7 for v in ints)
            or type(md_min_steps) is not int or not 0<=md_min_steps<md_steps
            or type(seed) is not int or not 0<=seed<2**63 or walkers*n*64>=2**31
            or not np.isfinite(positive).all() or min(positive)<=0 or temperature>max_temperature
            or (hh_max is not None and (not np.isfinite(hh_max) or hh_max<=0))
            or not np.isfinite(atoms.positions).all()):
        raise ValueError("Invalid hopping controls or structure")
    if surface_temperature is not None and (not np.isfinite(surface_temperature) or surface_temperature<0):
        raise ValueError("Invalid surface temperature")
    fixed,_ = selection(atoms,fixed_indices,active_indices,height_limit(fix_below,None,fix_mode))
    group = _indices(group,n,"group")
    if fixed[group].any():
        raise ValueError("Adsorbate group must be mobile")
    pairs,bounds,bonds = _topology(atoms,group,bond_min,bond_max,hh_max)
    geometry = _box(atoms)
    masses = atoms.get_masses()
    if not np.isfinite(masses).all() or min(masses)<=0:
        raise ValueError("Invalid masses")
    inverse = (~fixed)/masses
    current = np.repeat(atoms.positions[None],walkers,0)
    if initial_positions is not None:
        if restart is not None:
            raise ValueError("Cannot specify initial_positions with restart")
        starts = np.asarray(initial_positions, dtype=float)
        if starts.shape != current.shape or not np.isfinite(starts).all():
            raise ValueError("Expected finite initial_positions of shape (walkers, atoms, 3)")
        if not np.array_equal(starts[:, fixed], current[:, fixed]):
            raise ValueError("Inconsistent fixed layer in initial_positions")
        delta = starts[:, pairs[:,0]] - starts[:, pairs[:,1]]
        distances = find_mic(delta.reshape(-1,3),atoms.cell,atoms.pbc)[1].reshape(walkers,-1)
        if np.any(distances < bounds[:,0]) or np.any(distances > bounds[:,1]):
            raise ValueError("Inconsistent topology in initial_positions")
        current[:] = starts
    dev = engine.model.z_emb.weight.device
    if dev.type!='cuda':
        raise ValueError("Minima hopping requires CUDA")
    result = HoppingResult([],[],bonds,pairs,bounds,
                           np.tile([np.inf,0.],(len(pairs),1)),fixed,0.)
    temperatures = np.full(walkers,temperature,dtype=float)
    windows = np.full(walkers,energy_window,dtype=float)
    accepted = np.zeros(walkers,dtype=int)
    visited = [set() for _ in range(walkers)]
    first = 0
    if restart is not None:
        if (not np.array_equal(restart.fixed,fixed) or not np.array_equal(restart.pairs,pairs)
                or not np.array_equal(restart.bounds,bounds) or not restart.history
                or len(restart.history)%walkers):
            raise ValueError("Incompatible hopping checkpoint")
        result = restart
        first = len(result.history)//walkers
        if first>hops+1:
            raise ValueError("Requested fewer hops than already completed")
        for rec in result.history:
            j = rec['walker']
            if rec['action'] in ('initial','accept'):
                visited[j].add(rec['current'])
            accepted[j] = rec['current']
            current[j] = result.minima[accepted[j]].positions
            temperatures[j] = rec['next_temperature']
            windows[j] = rec['next_window']
        if first==hops+1:
            return result
    with torch.cuda.device(dev):
        stream = engine._solver_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.jit.optimized_execution(False):
            cap = torch.cuda.get_device_capability(dev)
            driver,kernels = libraries(cap)
            lib = _library(cap)
            batch = engine.prepare_batch([atoms]*walkers)
            pos = batch.positions.clone()
            if pos.dtype!=torch.float32:
                raise ValueError("Expected float32 HPNN")
            def tensor(a):
                return torch.as_tensor(a,device=dev,dtype=torch.float64).contiguous()

            inv,box,limits = map(tensor,(inverse,geometry,np.column_stack((pairs,bounds**2))))
            x = tensor(current)
            previous = torch.empty_like(x)
            speeds = x.new_zeros(walkers,1<<max(5,(n-1).bit_length()),3)
            states = torch.empty((walkers,_STATE.itemsize),device=dev,dtype=torch.uint8)
            ids = torch.arange(walkers,device=dev)
            status = ids.new_zeros(4,dtype=torch.int32)
            ranges = x.new_empty(walkers,len(pairs),2)
            width = 64
            graph = None

            def reset():
                status.zero_()
                states.copy_(torch.as_tensor(initial.view('u1').reshape(walkers,-1),device=dev))
                x.copy_(tensor(current))
                pos.copy_(x.view(-1,3))
                speeds[:,:n].copy_(tensor(velocity))
                ranges[:,:,0].fill_(torch.inf)
                ranges[:,:,1].zero_()

            def step():
                energy,force = predict()
                if energy.dtype!=torch.float64 or force.dtype!=torch.float32:
                    raise ValueError("Unexpected HPNN output types")
                energy,force = energy.contiguous(),force.contiguous()
                check(lib.hop_step(stream.cuda_stream,walkers,n,len(pairs),len(geometry)-6,
                    md_min_steps,md_minima,md_steps,opt_steps,dt,fmax,
                    *_ptrs(status,states,inv,box,limits,x,speeds,previous,pos,
                           energy,force,ranges)))

            try:
                for hop in range(first,hops+1):
                    initial = np.zeros(walkers,dtype=_STATE)
                    initial['phase'] = int(hop==0)
                    initial['step'] = .05
                    velocity = np.zeros_like(current)
                    if hop:
                        rng = np.random.default_rng([seed,hop])
                        temp = np.broadcast_to(temperatures[:,None],(walkers,n)).copy()
                        if surface_temperature is not None:
                            temp.fill(surface_temperature)
                            temp[:,group] = temperatures[:,None]
                        velocity = rng.normal(size=current.shape)*np.sqrt(
                            ACC*KB*temp*inverse[None,:])[:,:,None]
                    while True:
                        if graph is None:
                            predict = _queue_predictor(engine,batch,ids,pos,status,width,stream,kernels)
                            graph = _Graph(driver,step,reset,status,(),())
                        reset()
                        _,seconds = graph.solve(stream,walkers,16,md_steps+opt_steps+2)
                        result.native_seconds += seconds
                        done,overflow,invalid,_ = status.tolist()
                        if overflow:
                            check(graph.release())
                            graph = None
                            width = max(2*width,overflow)
                            if walkers*n*width>=2**31:
                                raise ValueError("Too many neighbors")
                            continue
                        if invalid or done!=walkers:
                            raise FloatingPointError("Invalid hopping state or topology violation")
                        break
                    info = states.cpu().numpy().view(_STATE).ravel()
                    coords = x.cpu().numpy()
                    observed = np.sqrt(ranges.cpu().numpy())
                    result.distances[:,0] = np.minimum(result.distances[:,0],observed[:,:,0].min(0))
                    result.distances[:,1] = np.maximum(result.distances[:,1],observed[:,:,1].max(0))
                    for j,row in enumerate(info):
                        xyz = coords[j]
                        distances = find_mic(xyz[pairs[:,0]]-xyz[pairs[:,1]],atoms.cell,atoms.pbc)[1]
                        if (not np.array_equal(xyz[fixed],atoms.positions[fixed])
                                or np.any(distances<bounds[:,0]-1.e-9)
                                or np.any(distances>bounds[:,1]+1.e-9)):
                            raise RuntimeError("Independent topology/fixed layer check failed")
                        candidate = Minimum(xyz.copy(),float(row['energy']),float(row['fmax']))
                        record = dict(hop=hop,walker=j,energy=candidate.energy,fmax=candidate.fmax,
                            temperature=float(temperatures[j]),energy_window=float(windows[j]),
                            **{key:int(row[key]) for key in ('md','minima','relax','collisions','backtracks')})
                        if row['phase']!=2:
                            action = 'boundary' if row['phase']==4 else 'unconverged'
                            if not hop:
                                raise RuntimeError(f"Initial relaxation failed: {action}, fmax={candidate.fmax}")
                        else:
                            idx = next((k for k,m in enumerate(result.minima)
                                        if _same(atoms,group,fixed,xyz,m.positions,tolerance)),None)
                            if idx is None:
                                idx = len(result.minima)
                                result.minima.append(candidate)
                            elif candidate.energy < result.minima[idx].energy:
                                result.minima[idx] = candidate
                            record['minimum'] = idx
                            if not hop:
                                action = 'initial'
                            elif idx in visited[j]:
                                action = 'return' if idx==accepted[j] else 'revisit'
                                temperatures[j] = min(max_temperature,temperatures[j]*1.1)
                            else:
                                temperatures[j] /= 1.1
                                if candidate.energy < result.minima[accepted[j]].energy+windows[j]:
                                    action = 'accept'
                                    windows[j] *= .98
                                else:
                                    action = 'reject'
                                    windows[j] /= .98
                            if action in ('initial','accept'):
                                accepted[j] = idx
                                visited[j].add(idx)
                        record.update(action=action,current=int(accepted[j]),
                                      next_temperature=float(temperatures[j]),next_window=float(windows[j]))
                        result.history.append(record)
                    for j,idx in enumerate(accepted):
                        current[j] = result.minima[idx].positions
                    if callback:
                        callback(result)
            finally:
                if graph is not None:
                    check(graph.release())
    return result
