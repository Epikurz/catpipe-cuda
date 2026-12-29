"""GPU replica-exchange umbrellas and shared-bias well-tempered metadynamics."""
import ctypes as ct
from functools import lru_cache
import shutil
import numpy as np
import torch

from .bias import anchor_distance, coordinates, multi_coordinates, exchange, hills, walls
from .constraints import selection, height_limit, _indices
from .native import libraries, _compile, check, run_graph
from .relax import _ptrs, _queue_predictor
from .slow_growth import ACC, KB, _geometry


@lru_cache(None)
def _library(cap):
    lib = _compile("biased_md.cu", ["-Xcompiler=-fPIC", f"-arch=sm_{cap[0]}{cap[1]}"],
                   shutil.which("nvcc"))
    lib.biased_step.argtypes = ([ct.c_void_p,ct.c_int,ct.c_int,ct.c_uint64]
                               +[ct.c_double]*3+[ct.c_void_p]*9)
    return lib


def _anchors(anchor, n):
    indices = _indices([anchor] if np.isscalar(anchor) else anchor, n, "anchor")
    if not len(indices):
        raise ValueError("Specify at least one anchor")
    return indices


def _inputs(atoms, group, anchor, reference, metals, fixed, initial, centers,
            count, bounds, outer):
    n = len(atoms)
    group, ref, metal = [_indices(ids,n,label) for ids,label in
                         [(group,"group"),(reference,"reference"),(metals,"metals")]]
    anchor_ids = _anchors(anchor, n)
    if (not np.isin(anchor_ids, group).all() or not len(ref) or not len(metal) or fixed[group].any()
            or np.intersect1d(group,np.r_[ref,metal]).size):
        raise ValueError("Mobile group must contain anchor and exclude reference and metals")
    masses = atoms.get_masses()
    if not np.isfinite(masses).all() or np.any(masses<=0):
        raise ValueError("Invalid masses")
    x, a, _, inv, normal, start = _geometry(atoms,anchor_ids,ref,fixed,"height",masses)
    cell = np.asarray(atoms.cell)
    half = .5/np.linalg.norm(np.linalg.inv(cell),axis=0)
    if (np.any(half[atoms.pbc]<=outer) or (atoms.pbc[2] and max(start,bounds[1])>=half[2])
            or start<=0):
        raise ValueError("Check positive anchor height, vacuum and CN cutoff vs cell widths")
    offset = x-atoms.positions
    # Preserve the per-anchor image corrections supplied by _geometry.
    others = np.setdiff1d(group, anchor_ids)
    offset[others] = offset[anchor_ids[0]]
    xyz = np.broadcast_to(atoms.positions,(count,n,3)).copy()
    if initial is not None:
        if np.shape(initial)!=xyz.shape or not np.isfinite(initial).all():
            raise ValueError("Expected one unwrapped (n,3) input per walker")
        xyz[:] = initial
        if not np.allclose(xyz[:,fixed],atoms.positions[fixed],atol=1.e-6,rtol=0):
            raise ValueError("Initial fixed positions differ")
        xyz[:,fixed] = atoms.positions[fixed]
    xyz += offset
    if initial is None and centers is not None:
        xyz[:,group] += (centers-start)[:,None,None]*normal
    grad = a[:,None]*normal
    return xyz,offset,grad,metal,inv,normal


@torch.inference_mode(False)
@torch.enable_grad()
def sample(engine, atoms, *, group, anchor, reference, metals, method, steps,
           centers=None, spring=8., swap=50, walkers=4, bounds=None, wall=20.,
           sigma=(.1,.1), hill=.025, pace=100, factor=10., inner=1.8, outer=3.,
           temperature=300., friction=.02, dt=.5, equil=1000, stride=50, seed=42,
           fixed_indices=(), active_indices=None, fix_below=None, fix_mode=None,
           initial=None, track_bonds=None, asymmetry=False,
           distance_centers=None, distance_spring=12.):
    """All walkers use the same slab and fixed mask. Distances in Å, time in fs."""
    umbrella = method=="umbrella"
    if method not in ("umbrella","metad"):
        raise ValueError("Choose umbrella or metad")
    if asymmetry and (umbrella or len(_anchors(anchor,len(atoms))) != 2):
        raise ValueError("Asymmetry requires metad with two anchors")
    if (not all(type(i) is int and 0<i<2**31 for i in [steps,walkers,pace,stride])
            or not all(type(i) is int and 0<=i<2**31 for i in [equil,swap])
            or type(seed) is not int or not 0<=seed<2**63 or equil+steps>=2**31-1
            or np.shape(sigma)!=((3,) if asymmetry else (2,)) or not np.isfinite([dt,temperature,friction,spring,
                    wall,hill,factor,inner,outer,*sigma]).all()
            or min(dt,temperature,friction,spring,wall,hill,inner,*sigma)<=0
            or outer<=inner or factor<=1):
        raise ValueError("Invalid sampling parameters")
    joint = distance_centers is not None
    if joint and (not umbrella or len(_anchors(anchor,len(atoms)))!=2):
        raise ValueError("Distance umbrellas require two anchors and method=umbrella")
    if umbrella:
        centers = np.asarray(centers,dtype=float)
        if joint:
            distance_centers = np.asarray(distance_centers,dtype=float)
            if (centers.ndim!=1 or len(centers)<2 or distance_centers.shape!=centers.shape
                    or not np.isfinite(distance_spring) or distance_spring<=0
                    or not np.isfinite([centers,distance_centers]).all()
                    or min(centers.min(),distance_centers.min())<=0 or initial is None):
                raise ValueError("Supply positive paired centers, distance spring and initial frames")
        elif (centers.ndim!=1 or len(centers)<2 or not np.isfinite(centers).all()
                or centers[0]<=0 or (np.diff(centers)<=0).any()):
            raise ValueError("Supply ascending positive umbrella centers")
        walkers = len(centers)
        bounds = (centers.min(),centers.max())
    elif (centers is not None or steps<pace or np.shape(bounds)!=(2,)
          or not np.isfinite(bounds).all() or not 0<bounds[0]<bounds[1]):
        raise ValueError("Supply metad height bounds and at least one deposition interval")
    fixed,_ = selection(atoms,fixed_indices,active_indices,height_limit(fix_below,None,fix_mode))
    xyz,offset,grad,metal,inv,normal = _inputs(atoms,group,anchor,reference,metals,fixed,
                                               initial,centers,walkers,bounds,outer)
    anchors = _anchors(anchor, len(atoms))
    pairs = [] if track_bonds is None else list(track_bonds)
    if pairs and np.shape(pairs) != (len(pairs),2):
        raise ValueError("track_bonds expects pairs of atom indices")
    pairs = np.asarray([_indices(pair,len(atoms),"bond") for pair in pairs], dtype=int)
    dev = engine.model.z_emb.weight.device
    if dev.type!='cuda' or walkers*len(atoms)*64 >= 2**31:
        raise ValueError("Expected CUDA and a smaller batch")
    total = equil+steps+1
    rng = np.random.default_rng(seed)
    kt = temperature*KB
    with torch.cuda.device(dev):
        stream = engine._solver_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.jit.optimized_execution(False):
            def tensor(value,dtype=torch.float64):
                return torch.as_tensor(value,device=dev,dtype=dtype).contiguous()

            cap = torch.cuda.get_device_capability(dev)
            driver,kernels = libraries(cap)
            lib = _library(cap)
            batch = engine.prepare_batch([atoms]*walkers)
            pos = batch.positions.clone()
            if pos.dtype!=torch.float32:
                raise ValueError("Expected float32 model input")
            x0 = tensor(xyz)
            v0 = tensor(rng.normal(size=xyz.shape)*np.sqrt(ACC*kt*inv[:,None]))
            x,v = x0.clone(),v0.clone()
            mass_inv = tensor(inv)
            axis = tensor(normal)
            metal_ids = tensor(metal,torch.long)
            anchor_ids = tensor(anchors,torch.long)
            if len(pairs):
                first, second = tensor(pairs.T,torch.long)
            zgrad = tensor(grad)
            cell = tensor(np.asarray(atoms.cell))
            inverse = tensor(np.linalg.inv(atoms.cell))
            pbc = tensor(atoms.pbc)
            ids = torch.arange(walkers,device=dev)
            order = ids.clone()
            status = ids.new_zeros(4,dtype=torch.int32)
            index = ids.new_zeros(1)
            records = x.new_empty(total,walkers,7)
            if len(anchors)>1:
                contacts = x.new_empty(total,walkers,len(anchors),3)
            if len(pairs):
                lengths = x.new_empty(total,walkers,len(pairs))
            snapshots = x.new_empty((total-1)//stride+2,*xyz.shape)
            if umbrella:
                center = tensor(centers)
                if joint:
                    center = torch.stack((center,tensor(distance_centers)),1)
                    stiffness = tensor([spring,distance_spring])
                    distances = x.new_empty(total,walkers)
                else:
                    stiffness = spring
                counts = ids.new_zeros(2,walkers-1)
                draws = tensor(rng.random(((total-1)//max(1,swap)+1 if swap else 1,walkers-1)))
            else:
                widths = tensor(sigma)
                history = x.new_zeros(steps//pace+1,walkers,len(sigma)+1)

            def reset():
                status.zero_()
                index.zero_()
                order.copy_(ids)
                x.copy_(x0)
                v.copy_(v0)
                pos.copy_(x.view(-1,3))
                if umbrella:
                    counts.zero_()
                else:
                    history.zero_()

            def step():
                energy,force = predict()
                if len(anchors)==1:
                    cv,cn_grad,near = coordinates(x,zgrad,int(anchors[0]),metal_ids,cell,inverse,pbc,inner,outer)
                else:
                    cv,cn_grad,near,sites,*extra = multi_coordinates(
                        x,zgrad,anchor_ids,metal_ids,cell,inverse,pbc,inner,outer,axis,asymmetry)
                    contacts.index_copy_(0,index,sites.index_select(0,order).unsqueeze(0))
                if len(pairs):
                    delta = x.index_select(1,first)-x.index_select(1,second)
                    delta = delta-((delta@inverse).round()*pbc)@cell
                    bonds = delta.square().sum(-1).sqrt()
                    lengths.index_copy_(0,index,bonds.index_select(0,order).unsqueeze(0))
                z = cv[:,0]
                if umbrella:
                    coord = z
                    if joint:
                        distance, dgrad = anchor_distance(x,anchor_ids,cell,inverse,pbc)
                        distances.index_copy_(0,index,distance.index_select(0,order)[None])
                        coord = torch.stack((z,distance),1)
                    delta = coord.index_select(0,order)-center
                    energy_bias = .5*stiffness*delta.square()
                    old = torch.zeros_like(coord).index_copy_(0,order,-stiffness*delta)
                    new_order = order
                    if swap:
                        event = index//swap
                        active = (index>0)&(index%swap==0)
                        parity = (event-1)%2 if walkers>2 else event*0
                        uniform = draws.index_select(0,event)[0]
                        new_order,tried,success = exchange(order,coord,center,stiffness,kt,parity,uniform,active)
                        counts[0].add_(tried)
                        counts[1].add_(success)
                    new = torch.zeros_like(coord).index_copy_(
                        0,new_order,-stiffness*(coord.index_select(0,new_order)-center))
                    if joint:
                        energy_bias = energy_bias.sum(1)
                        before = old[:,0,None,None]*zgrad+old[:,1,None,None]*dgrad
                        after = new[:,0,None,None]*zgrad+new[:,1,None,None]*dgrad
                    else:
                        before = old[:,None,None]*zgrad
                        after = new[:,None,None]*zgrad
                else:
                    bias,old = hills(cv,history[:-1].view(-1,len(sigma)+1),widths)
                    wall_energy,wall_force = walls(z,*bounds,wall)
                    energy_bias = bias+wall_energy
                    amplitude = hill*torch.exp(-bias/(kt*(factor-1.)))
                    deposit = ((index-equil)%pace==0)&(index>equil)
                    # The last row is a scratch slot, excluded from all sums.
                    dest = torch.where(deposit,(index-equil)//pace-1,history.size(0)-1)
                    added = torch.cat((cv,(amplitude*deposit)[:,None]),1)
                    history.index_copy_(0,dest,added.unsqueeze(0))
                    _,increment = hills(cv,added,widths)
                    before = (old[:,0]+wall_force)[:,None,None]*zgrad+old[:,1,None,None]*cn_grad
                    after = before+increment[:,0,None,None]*zgrad+increment[:,1,None,None]*cn_grad
                    if asymmetry:
                        before = before+old[:,2,None,None]*extra[0]
                        after = after+(old[:,2]+increment[:,2])[:,None,None]*extra[0]
                rise = ((x-x0).index_select(1,metal_ids)*axis).sum(-1).max(1).values
                row = torch.stack((z,cv[:,1],near,rise,energy.reshape(-1)),dim=1).index_select(0,order)
                row = torch.cat((row,energy_bias[:,None],order[:,None].double()),dim=1)
                records.index_copy_(0,index,row.unsqueeze(0))
                dest = torch.where(index%stride==0,index//stride,snapshots.size(0)-1)
                snapshots.index_copy_(0,dest,x.unsqueeze(0))
                if umbrella:
                    order.copy_(new_order)
                f = force.double().contiguous()
                before,after = before.contiguous(),after.contiguous()
                check(lib.biased_step(stream.cuda_stream,walkers,len(atoms),seed,dt,
                       float(np.exp(-dt*friction)),kt,*_ptrs(index,mass_inv,f,before,
                       after,x,v,pos,status)))
                index.add_(1)
                status[:1].copy_(index==total)

            width = 64
            while True:
                predict = _queue_predictor(engine,batch,ids,pos,status,width,stream,kernels)
                _,seconds = run_graph(driver,step,reset,stream,status,1,64,total)
                done,overflow,invalid,_ = status.tolist()
                if overflow:
                    width = max(2*width,overflow)
                    if walkers*len(atoms)*width>=2**31:
                        raise ValueError("Too many neighbors")
                    continue
                if invalid or done!=1:
                    raise FloatingPointError("Invalid biased MD trajectory")
                break
            steps_saved = np.unique(np.r_[np.arange(0,total,stride),total-1])
            frames = snapshots[:len(steps_saved)].cpu().numpy()-offset
            data = records.cpu().numpy()
            if not np.isfinite(data).all() or not np.isfinite(frames).all():
                raise FloatingPointError("Nonfinite biased MD data")
            result = dict(records=data,frames=frames,frame_steps=steps_saved,
                          fixed=fixed,native_s=seconds,equil=equil,temperature=temperature)
            if len(anchors)>1:
                result.update(anchors=anchors,contacts=contacts.cpu().numpy())
                if asymmetry:
                    cn = result["contacts"][:,:,:,1]
                    result["asymmetry"] = (cn[:,:,0]-cn[:,:,1])**2
            if len(pairs):
                result.update(bond_pairs=pairs,bond_lengths=lengths.cpu().numpy())
            if umbrella:
                if joint:
                    result.update(distance_centers=distance_centers,distance_spring=distance_spring,
                                  distances=distances.cpu().numpy())
                result.update(centers=centers,spring=spring,exchange=counts.cpu().numpy())
            else:
                result.update(hills=history[:-1].cpu().numpy(),factor=factor,
                              sigma=np.asarray(sigma),bounds=np.asarray(bounds))
            return result


def save_monitors(result, folder):
    """Per-state production diagnostics, without classifying or restraining bonds."""
    from pathlib import Path
    prod = slice(int(result["equil"])+1, None)
    states = len(result["records"][0])
    cols = [np.arange(states)]
    names = ["state"]
    if "contacts" in result:
        sites = result["contacts"][prod]
        for i, idx in enumerate(result["anchors"]):
            cols.extend(sites[:,:,i].mean(0).T)
            names.extend([f"height_{idx}_A",f"CN_{idx}",f"nearest_{idx}_A"])
        cols.extend(np.ptp(sites[:,:,:,:2],axis=2).mean(0).T)
        names.extend(["mean_height_spread_A","mean_CN_spread"])
    if "bond_lengths" in result:
        bonds = result["bond_lengths"][prod]
        for i,(left,right) in enumerate(result["bond_pairs"]):
            dist = bonds[:,:,i]
            cols.extend([dist.min(0),dist.mean(0),dist.max(0)])
            names.extend([f"{label}_{left}_{right}_A" for label in ("min","mean","max")])
    if len(cols)>1:
        np.savetxt(Path(folder)/"monitors.csv",np.column_stack(cols),header=",".join(names),
                   comments="",delimiter=",",fmt="%.10g")
