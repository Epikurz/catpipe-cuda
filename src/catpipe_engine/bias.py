"""Differentiable height, local contact count and biases, in Å and eV."""
import torch


def _switch(dr, inner, outer):
    r = dr.square().sum(-1).clamp_min(1.e-20).sqrt()
    t = ((r-inner)/(outer-inner)).clamp(0., 1.)
    contacts = 1.-t**3*(10.-15.*t+6.*t**2)
    derivative = -30.*(t*(1.-t))**2/(outer-inner)
    pair = dr*(derivative/r).unsqueeze(-1)
    return r, contacts, pair


def coordinates(x, height_grad, anchor, metals, cell, inverse, pbc, inner, outer):
    """Analytic CN gradient. Require cutoff inside the perpendicular half widths."""
    z = (x*height_grad).sum((1, 2))
    dr = x[:, anchor:anchor+1]-x.index_select(1, metals)
    dr = dr-((dr@inverse).round()*pbc)@cell
    r, contacts, pair = _switch(dr, inner, outer)
    grad = torch.zeros_like(x)
    grad.index_copy_(1, metals, -pair)
    grad[:, anchor] = pair.sum(1)
    return torch.stack((z, contacts.sum(1)), dim=1), grad, r.min(1).values


def multi_coordinates(x, height_grad, anchors, metals, cell, inverse, pbc, inner, outer, axis, asymmetry=False):
    """Height of anchor COM and summed contacts. Site rows are (height, CN, nearest)."""
    # Each anchor uses the same reference layer and switch as the single-site CV.
    center = (x*height_grad).sum((1,2))
    sites = x.index_select(1,anchors)
    ref = -((x*axis).sum(2)*(height_grad*axis).sum(1).clamp_max(0.)).sum(1)
    dr = sites[:,:,None,:]-x.index_select(1,metals)[:,None,:,:]
    dr = dr-((dr@inverse).round()*pbc)@cell
    r, contacts, pair = _switch(dr, inner, outer)
    grad = torch.zeros_like(x)
    grad.index_copy_(1, metals, -pair.sum(1))
    grad.index_copy_(1, anchors, pair.sum(2))
    cn, nearest = contacts.sum(2), r.min(2).values
    details = torch.stack(((sites*axis).sum(2)-ref[:,None],cn,nearest),dim=2)
    if asymmetry:
        if len(anchors) != 2:
            raise ValueError("Asymmetry requires two anchors")
        delta = cn[:,0]-cn[:,1]
        weighted = torch.stack((pair[:,0], -pair[:,1]),1)*(2*delta[:,None,None,None])
        extra = torch.zeros_like(x)
        extra.index_copy_(1, metals, -weighted.sum(1))
        extra.index_copy_(1, anchors, weighted.sum(2))
        cv = torch.stack((center, cn.sum(1), delta.square()),1)
        return cv, grad, nearest.min(1).values, details, extra
    return torch.stack((center,cn.sum(1)),1), grad, nearest.min(1).values, details


def exchange(order, z, centers, k, kt, parity, uniform, attempt):
    """order maps window to walker. Disjoint swaps share one uniform per pair."""
    q = z.index_select(0, order)
    delta = k*(centers[1:]-centers[:-1])*(q[1:]-q[:-1])
    if delta.ndim == 2:
        delta = delta.sum(1)
    active = attempt & (torch.arange(len(delta), device=z.device)%2 == parity)
    accept = active & (uniform.log() < -delta/kt)
    shifts = torch.nn.functional.pad(accept.long(), (0, 1))
    updated = order
    updated = torch.where(shifts.bool(), order.roll(-1), updated)
    updated = torch.where(shifts.roll(1).bool(), order.roll(1), updated)
    return updated, active, accept


def hills(cv, history, sigma):
    """Shared history. Columns contain CV centers followed by deposited energy."""
    diff = cv[:, None]-history[None, :, :-1]
    weights = history[None, :, -1]*torch.exp(-.5*(diff/sigma).square().sum(-1))
    force = (weights.unsqueeze(-1)*diff).sum(1)/sigma.square()
    return weights.sum(1), force


def walls(z, low, high, k):
    offset = z-z.clamp(low, high)
    return .5*k*offset.square(), -k*offset


def anchor_distance(x, anchors, cell, inverse, pbc):
    """Two-anchor distance and gradient, using the same images as bond tracking."""
    sites = x.index_select(1, anchors)
    dr = sites[:,0]-sites[:,1]
    dr = dr-((dr@inverse).round()*pbc)@cell
    distance = dr.norm(dim=1)
    unit = dr/distance.clamp_min(1.e-12)[:,None]
    grad = torch.zeros_like(x)
    grad.index_copy_(1, anchors, torch.stack((unit,-unit),1))
    return distance, grad
