"""Independent FT2DP v2.2 and DPA-3.1-3M inference. Dynamic RepFlow on compact directed graphs."""
from itertools import product
import math

import torch
from torch import nn


def _validate(params):
    desc = params["descriptor"]
    fit = params["fitting_net"]
    if desc.get("type") != "dpa3":
        raise ValueError("Expected DPA3 descriptor")
    # DeepMD accepts both spellings for the same thresholded SiLU.
    if desc.get("activation_function") not in ("silut:3.0", "custom_silu:3.0"):
        raise ValueError("Unsupported DPA3 descriptor activation")
    flow = desc["repflow"]
    for group, expected in (
        (desc, dict(type="dpa3", precision="float32",
                    use_tebd_bias=False, concat_output_tebd=False)),
        (fit, dict(neuron=[240, 240, 240], resnet_dt=True, dim_case_embd=31,
                   activation_function="custom_silu:3.0", precision="float32", type="ener")),
        (flow, dict(n_dim=128, e_dim=64, a_dim=32, axis_neuron=4,
                    a_compress_rate=1, a_compress_e_rate=2, a_compress_use_split=True,
                    update_angle=True, smooth_edge_update=True, use_dynamic_sel=True,
                    use_exp_switch=True, update_style="res_residual", n_multi_edge_message=1)),
    ):
        for key, value in expected.items():
            if group.get(key) != value:
                raise ValueError(f"Unsupported DPA3 setting {key}={group.get(key)!r}")
    for group, keys in (
        (params, ("atom_exclude_types", "pair_exclude_types", "spin", "use_srtab")),
        (desc, ("exclude_types", "env_protection", "use_econf_tebd", "add_chg_spin_ebd")),
        (fit, ("numb_fparam", "numb_aparam", "atom_ener")),
        (flow, ("edge_init_use_dist", "sequential_update")),
    ):
        if any(group.get(k) for k in keys):
            raise ValueError("Unsupported DPA3 model options")
    return flow


def _sum(values, owners, size):
    return values.new_zeros((size, values.size(1))).index_add_(0, owners, values)


def _switch(r, start):
    return torch.exp(-torch.exp((r - start) * (20 / start)))


def _angles(i, distance, rank, cfg, size):
    # All ordered pairs including j=k, in owner-major order. No 300 x 300 padding.
    eligible = (distance[:, 0] < cfg["a_rcut"]) & (rank < cfg["a_sel"])
    ids = eligible.nonzero().flatten()
    counts = i.new_zeros(size).index_add_(0, i[ids], torch.ones_like(ids))
    pairs = counts.square()
    owner = torch.repeat_interleave(torch.arange(size, device=i.device), pairs)
    local = torch.arange(owner.numel(), device=i.device) - (pairs.cumsum(0)-pairs)[owner]
    first = (counts.cumsum(0)-counts)[owner]
    width = counts[owner]
    return owner, ids[first + local // width], ids[first + local % width]


def _neighbors(x, box, cfg):
    batch, n, _ = x.shape
    cutoff = cfg["e_rcut"]
    if box is None:
        shifts = x.new_zeros((batch, 1, 3))
    else:
        cell = box.reshape(batch, 3, 3)
        inv = torch.linalg.inv(cell)
        # Reciprocal face heights also cover skew cells and multiple periodic copies.
        extent = (cutoff * inv.norm(dim=1)).amax(0).ceil().long().tolist()
        grid = x.new_tensor(list(product(*(range(-k, k+1) for k in extent))))
        shifts = grid @ cell
        x = ((x @ inv) % 1.0) @ cell
    center = x.float()
    ghosts = (x[:, None] + shifts[:, :, None]).flatten(1, 2).float()
    with torch.no_grad():
        # Bound workspace for larger slabs. Keep the zero translation's self out
        # but retain self images in short cells.
        self_id = torch.arange(n, device=x.device) + (shifts.size(1)//2)*n
        pieces = []
        for lo in range(0, n, 64):
            r = torch.cdist(center[:, lo:lo+64], ghosts,
                            compute_mode="donot_use_mm_for_euclid_dist")
            r.scatter_(2, self_id[lo:lo+64].view(1, -1, 1).expand(batch, -1, 1), math.inf)
            values, indices = r.topk(min(cfg["e_sel"], r.size(2)), largest=False)
            frame, atom, rank = (values <= cutoff).nonzero(as_tuple=True)
            pieces.append(torch.stack((frame, atom+lo, rank, indices[frame, atom, rank])))
        edges = torch.cat(pieces, 1)
        # Each chunk includes all frames. Restore frame-major ordering before
        # constructing CSR angle offsets, preserving per-atom distance ranks.
        if len(pieces) > 1 and batch > 1:
            edges = edges.index_select(1, edges[0].argsort(stable=True))
        frame, atom, rank, ghost = edges
    delta = ghosts[frame, ghost] - center[frame, atom]
    return frame*n+atom, frame*n+ghost % n, rank, delta


class FT2DP(nn.Module):
    def __init__(self, path, head, fused=True):
        super().__init__()
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]
        heads = state["_extra_state"]["model_params"]["model_dict"]
        if head not in heads:
            raise ValueError(f"Unknown DPA3 head {head!r}, expected one of {list(heads)}")
        params = heads[head]
        self.cfg = _validate(params)
        if not 0 < self.cfg["a_rcut"] <= self.cfg["e_rcut"]:
            raise ValueError("Invalid angular cutoff")
        self.symbols = params["type_map"]
        self.fused = fused
        prefix = f"model.{head}.atomic_model."
        self.weights = nn.ParameterDict()
        for key, value in state.items():
            if key.startswith(prefix) and "._networks." not in key:
                name = key[len(prefix):].removeprefix("descriptor.repflows.")
                name = name.replace("fitting_net.filter_layers.networks.0.layers.", "fit.")
                self.weights[name.replace(".", "_")] = nn.Parameter(value, requires_grad=False)
        if len(self.symbols) != self.weights["out_bias"].size(1):
            raise ValueError("Inconsistent FT2DP type map")
        self.scale = self.cfg["e_sel"] / self.cfg["sel_reduce_factor"]
        self.angle_scale = self.cfg["a_sel"] / self.cfg["sel_reduce_factor"]
        self.sigmoid_at_cutoff = 1 / (1 + math.exp(-3))

    def act(self, x):
        s = self.sigmoid_at_cutoff
        slope = s + 3*s*(1-s)
        if self.fused and x.is_cuda:
            from .dpa3 import _Activate
            return _Activate.apply(x, 3., slope, 3*s)
        return torch.where(x >= 3, torch.tanh((x-3)*slope)+3*s, x*torch.sigmoid(x))

    def linear(self, name, x):
        return self.act(x @ self.weights[name+"_matrix"] + self.weights[name+"_bias"])

    def _layer(self, step, node, edge, angle, graph):
        i, j, owner, ij, ik, vec, sw, aw = graph
        w = self.weights
        p = f"layers_{step}_"
        size = len(node)

        def invariant(feat):
            width = feat.size(1)
            moment = (vec[:, :, None] * (feat*sw)[:, None, :]).flatten(1)
            moment = _sum(moment, i, size).view(size, 3, width) * (self.scale**-.5)
            return ((moment[:, :, :4].transpose(1, 2) @ moment)/3).flatten(1)

        def edge_update(name):
            a, b, c = w[p+name+"_matrix"].split([128, 128, 64])
            y = w[p+name+"_bias"] + (node@a).index_select(0, i)
            return self.act(y + edge@c + (node@b).index_select(0, j))

        def angle_update(name):
            a, b, c, d = w[p+name+"_matrix"].chunk(4)
            y = w[p+name+"_bias"] + (node[:, :32]@b).index_select(0, owner)
            y = y + (edge[:, :32]@c).index_select(0, ik)
            y = y + (edge[:, :32]@d).index_select(0, ij)
            return self.act(y + angle@a)

        sym = torch.cat((invariant(edge), invariant(node.index_select(0, j))), 1)
        message = _sum(edge_update("node_edge_linear")*sw, i, size) / self.scale
        updated = node + w[p+"n_residual_0"] * self.linear(p+"node_self_mlp", node)
        updated = updated + w[p+"n_residual_1"] * self.linear(p+"node_sym_linear", sym)
        updated = updated + w[p+"n_residual_2"] * message
        # Only the final node features enter the energy head.
        if step+1 == self.cfg["nlayers"]:
            return updated, edge, angle
        angular = _sum(angle_update("edge_angle_linear1")*aw, ij, len(edge))
        angular = self.linear(p+"edge_angle_linear2", angular / math.sqrt(self.angle_scale))
        e = edge + w[p+"e_residual_0"] * edge_update("edge_self_linear")
        e = e + w[p+"e_residual_1"] * angular
        a = angle + w[p+"a_residual_0"] * angle_update("angle_self_linear")
        return updated, e, a

    def forward(self, coord, atype, box):
        w = self.weights
        z = atype.flatten()
        x = coord.detach().requires_grad_(True)
        i, j, rank, delta = _neighbors(x, box, self.cfg)
        r = delta.norm(dim=1, keepdim=True)
        owner, ij, ik = _angles(i, r, rank, self.cfg, len(z))
        sw = _switch(r, self.cfg["e_rcut_smth"])
        angle_weight = _switch(r, self.cfg["a_rcut_smth"])
        aw = angle_weight[ij] * angle_weight[ik]
        env = torch.cat((r.reciprocal(), delta/r.square()), 1) * sw
        env = (env - w["mean"][z[i], rank]) / w["stddev"][z[i], rank]
        unit = delta/(r+1e-6)
        cosine = (unit[ij]*unit[ik]).sum(1, keepdim=True)*(1-1e-6)
        angle = (cosine/math.sqrt(math.pi)) @ w["angle_embd_matrix"]
        node = self.act(w["descriptor_type_embedding_embedding_embedding_net_layers_0_matrix"][z])
        edge = self.linear("edge_embd", env[:, :1])
        graph = i, j, owner, ij, ik, env[:, 1:], sw, aw
        for step in range(self.cfg["nlayers"]):
            node, edge, angle = self._layer(step, node, edge, angle, graph)
        h = self.linear("fit_0", torch.cat((node, w["fitting_net_case_embd"].expand(len(z), -1)), 1))
        for layer in ("fit_1", "fit_2"):
            h = h + self.linear(layer, h)*w[layer+"_idt"]
        atomic = h @ w["fit_3_matrix"] + w["fit_3_bias"] + w["fitting_net_bias_atom_e"][z].float()
        energy = (atomic.double() + w["out_bias"][0, z]).view_as(atype).sum(1)
        force = -torch.autograd.grad(energy.sum(), x)[0]
        return {"energy": energy.detach(), "force": force}
