"""Bounded dense periodic neighbor search for homogeneous small batches."""
import math
import torch
from fairchem.core.models.base import GraphData


def dense_graph(model, data):
    pos, cell = data.pos, data.cell
    b = len(data.natoms)
    k, radius = model.max_neighbors, model.cutoff
    if (not b or len(pos)%b or not model.otf_graph or not model.use_pbc
        or model.use_pbc_single or not model.enforce_max_neighbors_strictly
        or pos.dtype!=torch.float32 or cell.dtype!=torch.float32
        or getattr(data,'pbc',None) is None or data.pbc.numel()!=3*b):
        return None
    n = len(pos)//b
    if n<1 or n>256:
        return None
    pbc = data.pbc.view(b,3)
    valid = (data.natoms==n).all() & (pbc==pbc[:1]).all()
    normals = torch.cross(cell.roll(-1,1),cell.roll(1,1),dim=-1)
    volume = (cell[:,0]*normals[:,0]).sum(-1)
    reps = (radius*(normals/volume[:,None,None]).norm(dim=-1)).ceil()
    limits = torch.where(pbc,reps,0.).amax(0)
    limits = torch.where(valid,limits,-1.).tolist()
    if any(not math.isfinite(x) or x<0 for x in limits):
        return None
    count = math.prod(2*int(x)+1 for x in limits)
    if b*n*n*count>8_000_000 or n*count<=k:
        return None
    shifts = torch.cartesian_prod(*(torch.arange(-x,x+1,device=pos.device) for x in limits))
    offsets = cell.transpose(1,2).bmm(shifts.T.expand(b,-1,-1))
    xyz = pos.view(b,n,3)
    image = xyz[:,:,:,None]+offsets[:,None]
    d2 = (xyz[:,:,None,:,None]-image[:,None]).square().sum(3).flatten(2)
    # Match the original compact row width and order before sorting.
    # Even padding with extra infinities can change which tied edge is kept.
    device = pos.device
    d2 = d2.view(b*n,-1)
    valid = (d2>0.0001) & (d2<=radius**2)
    sizes = valid.sum(1)
    lo,hi = torch.stack(torch.aminmax(sizes)).tolist()
    if lo<k:
        return None
    rows,cols = valid.nonzero(as_tuple=True)
    start = sizes.cumsum(0)-sizes
    slot = torch.arange(len(rows),device=device)-start[rows]
    compact = pos.new_full((b*n,hi),float('inf'))
    compact[rows,slot] = d2[rows,cols]
    selected = compact.sort(1).indices[:,:k].sort(1).values
    ids = cols[selected+start[:,None]].reshape(b,-1)
    src = (ids//count + n*torch.arange(b,device=device)[:,None]).flatten()
    dst = torch.arange(b*n,device=device)[:,None].expand(-1,k).flatten()
    images = shifts[ids.flatten()%count]
    trans = images.view(-1,1,3).bmm(cell.repeat_interleave(n*k,0)).view(-1,3)
    vec = pos[src]-pos[dst]+trans
    return GraphData(edge_index=torch.stack((src,dst)),edge_distance=vec.norm(dim=-1),
                     edge_distance_vec=vec,cell_offsets=images,offset_distances=trans,
                     neighbors=data.natoms*k,batch_full=data.batch,
                     atomic_numbers_full=data.atomic_numbers.long())
