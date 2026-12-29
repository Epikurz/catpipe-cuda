"""Validate legacy FAIR-Chem V1 direct-force checkpoints before allocating CUDA buffers."""
import math
from collections.abc import Mapping


def unpack(checkpoint):
    try:
        config = checkpoint['config']
        attrs = dict(config['model_attributes'])
        weights = checkpoint['state_dict']
        scales = tuple(tuple(float(checkpoint['normalizers'][key][field])
                             for field in ('std', 'mean'))
                       for key in ('target', 'grad_target'))
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("Expected FAIR-Chem V1 model_attributes, state_dict and "
                         "scalar target/grad_target normalizers") from exc
    name = config.get('model', 'equiformer_v2')
    if name != 'equiformer_v2':
        raise ValueError(f"Expected legacy equiformer_v2 checkpoint, got {name!r}")
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError("Empty or invalid EquiformerV2 state_dict")
    if any(not attrs.get(key, True) for key in ('use_pbc', 'regress_forces', 'otf_graph')):
        raise ValueError("CC requires periodic on-the-fly graphs and direct forces")
    if attrs.get('use_energy_lin_ref') and not attrs.get('load_energy_lin_ref'):
        raise ValueError("Requested energy linear references are missing")
    if any(not math.isfinite(std) or std <= 0 or not math.isfinite(mean)
           for std, mean in scales):
        raise ValueError("Invalid EquiformerV2 normalizers")
    state = {}
    for key, value in weights.items():
        while key.startswith("module."):
            key = key[7:]
        if key in state:
            raise ValueError(f"Duplicate parameter {key}")
        state[key] = value
    return attrs, state, scales


def packed_layout(net):
    if len(net.lmax_list) != 1 or len(net.mmax_list) != 1:
        return False
    return ((net.lmax_list[0], net.mmax_list[0]) in {(4, 2), (6, 2), (6, 3)}
            and net.sphere_channels == 128 and net.attn_hidden_channels == 64
            and net.attn_activation == net.ffn_activation == 'silu'
            and net.grid_resolution == 18 and net.use_grid_mlp
            and net.use_sep_s2_act and not net.use_gate_act
            and not net.use_s2_act_attn and not net.use_m_share_rad
            and net.use_atom_edge_embedding and not net.share_atom_edge_embedding)
