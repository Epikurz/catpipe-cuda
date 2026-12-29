import pytest
from catpipe_engine.backends import resolve_backend, create_engine
from catpipe_app import project


def test_explicit_eqv2():
    assert resolve_backend("oc.pt","eqv2")=="eqv2"
    assert resolve_backend("old.pt")=="hpnn"
    with pytest.raises(ValueError):
        resolve_backend("oc.tmace","eqv2")
    for args in (dict(d3=True),dict(device="cpu"),dict(batch_size=0)):
        with pytest.raises(ValueError):
            create_engine("oc.pt",backend="eqv2",**args)


def test_eqv2_config(tmp_path):
    model = tmp_path/"oc.pt"
    model.write_bytes(b"dummy")
    project.init(tmp_path,model=model,example_surface=True,template="co")
    path = tmp_path/"catpipe.toml"
    lines = [x for x in path.read_text().splitlines() if not x.startswith("dispersion")]
    config = "\n".join(lines).replace("[calculator]",'[calculator]\nbackend = "eqv2"')
    path.write_text(config)
    p = project.load(path)
    assert p.backend=="eqv2" and not p.plan["with_D3"]
    path.write_text(config.replace("[calculator]",'[calculator]\ndispersion = "d3"'))
    with pytest.raises(ValueError,match="dispersion"):
        project.load(path)


@pytest.mark.parametrize("l,m,k", [(4, 2, 19), (6, 2, 29), (6, 3, 37)])
def test_eqv2_layout(l, m, k):
    from catpipe_engine.eqv2.fused_s2 import layout
    orders, permutation = layout(l, m)
    assert sorted(permutation) == list(range(k))
    expected = [0] * (l + 1)
    for order in range(1, m + 1):
        for signed in (order, -order):
            expected.extend([signed] * (l + 1 - order))
    assert [orders[i] for i in permutation] == expected


def test_eqv2_checkpoint_contract():
    from catpipe_engine.eqv2.checkpoint import unpack
    attrs = {}
    cp = dict(config=dict(model_attributes=attrs),
              state_dict={'module.module.layer.module.weight': 1},
              normalizers=dict(target=dict(mean=-1, std=25),
                               grad_target=dict(mean=0, std=.14)))
    _, state, scale = unpack(cp)
    assert state == {'layer.module.weight': 1}
    assert scale == ((25, -1), (.14, 0))
    for key in ('regress_forces', 'use_pbc', 'otf_graph'):
        attrs[key] = False
        with pytest.raises(ValueError, match='direct forces'):
            unpack(cp)
        attrs.clear()
    cp['normalizers']['target']['std'] = float('nan')
    with pytest.raises(ValueError, match='normalizers'):
        unpack(cp)


def test_eqv2_cuda_parity():
    """Opt-in regression against unmodified FAIR-Chem on changing coordinates."""
    import os
    import torch
    from ase.build import fcc111
    paths = os.environ.get("EQV2_TEST_MODELS", "")
    if not paths or not torch.cuda.is_available():
        pytest.skip("Set EQV2_TEST_MODELS to colon-separated local checkpoints on CUDA")
    for path in paths.split(os.pathsep):
        _check_parity(path, fcc111('Cu', (3, 3, 3), vacuum=9.0))


def _check_parity(path, atoms):
    import gc
    import torch
    import numpy as np
    atoms.positions += np.random.default_rng(5).normal(0, .02, atoms.positions.shape)
    atoms.pbc = True
    frames = [atoms.copy(), atoms.copy()]
    frames[1].positions[-1, 2] += .13
    expected = []
    for mode in ('reference', 'packed'):
        eng = create_engine(path, backend="eqv2", eqv2_mode=mode, batch_size=2)
        assert eng.eqv2_mode == mode
        batch = eng.prepare_batch(frames)
        for i in range(3):
            pos = batch.positions.clone()
            pos[-1, 2] += .01*i
            torch.manual_seed(120 + i)
            pred = eng.calculate_tensors(batch, pos)
            outputs = pred.energy.cpu(), pred.forces.cpu()
            if mode == 'reference':
                expected.append(outputs)
            else:
                for value, ref, atol in zip(outputs, expected[i], (2e-4, 1e-4)):
                    torch.testing.assert_close(value, ref, atol=atol, rtol=1e-6)
        if mode == 'packed':
            assert eng.fast.calls and eng.replay.hits
            eng.fast.remove()
        eng.clear_solver_cache()
        del eng, batch
        gc.collect()
