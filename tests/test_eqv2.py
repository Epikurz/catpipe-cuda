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
