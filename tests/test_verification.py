import json
from types import SimpleNamespace as NS

import pytest
from ase import Atoms
from ase.io import read

from catpipe_engine import AutoTSResult
from catpipe_engine._chem import GRAPH
from catpipe_engine.verification import verify_dissociation, archive_hit, write_indexes


def endpoint(sign,dist,energy):
    a = Atoms("FeCO",positions=[[1,1,1],[3,3,4],[3+dist,3,4]],cell=[12]*3,pbc=True)
    return NS(sign=sign,structure=a,relaxation=NS(energy=energy,positions=a.positions,
                                                 fmax=.01,converged=True))


@pytest.fixture
def rules():
    return NS(graph=str(GRAPH),factor=.7,ids=[1,2],name="CO",products=["C","O"],
              reaction={"broken_bond":[2,1]})


@pytest.mark.parametrize("sign",[-1,1])
def test_verified_new_sites(tmp_path,rules,sign):
    i,f = endpoint(sign,1.15,-3.),endpoint(-sign,3.,-2.)
    c = NS(plus=i if sign==1 else f,minus=f if sign==1 else i,status="mismatch",connected=False)
    v = verify_dissociation(c,rules,-1.)
    assert v["verified"] and not v["matched"] and v["initial_sign"]==sign
    assert v["energies"]["barrier_eV"]==2. and v["energies"]["reverse_barrier_eV"]==1.
    r = AutoTSResult(status="good",report=dict(verification=v),connectivity=c,
                     dimer=NS(energy=-1.,structure=endpoint(0,1.8,-1).structure))
    assert r.verified
    record = archive_hit(tmp_path,"test",r,{})
    assert write_indexes(tmp_path,[record])==dict(good=1,verified=1,strict_verified=0,matched=0)
    a,t,b = read(tmp_path/"verified/test/IS_TS_FS.arc",":",format="dmol-arc")
    assert [x.get_distance(1,2) for x in (a,t,b)]==pytest.approx([1.15,1.8,3.])
    c.connected,c.status,c.initial=True,"connected",i
    assert verify_dissociation(c,rules,-1.)["matched"]


@pytest.mark.parametrize("status",["unconverged","not_downhill","same_endpoint","mismatch"])
def test_failed_verification_keeps_good(tmp_path,rules,status):
    c = NS(plus=endpoint(1,1.15,-3.),minus=endpoint(-1,1.14,-2.),status=status,connected=False)
    v = verify_dissociation(c,rules,-1.)
    assert not v["verified"]
    r = AutoTSResult(status="good",report=dict(verification=v),connectivity=c,
                     dimer=NS(energy=-1.,structure=endpoint(0,1.8,-1).structure))
    write_indexes(tmp_path,[archive_hit(tmp_path,"test",r,{})])
    assert (tmp_path/"good/test/TSstr.arc").is_file()
    assert json.loads((tmp_path/"verified/index.json").read_text())==[]


@pytest.mark.parametrize("ids,bond", [([1, 2], [1, 2]), ([0, 1], None)])
def test_endpoint_species_override_mapping(rules, ids, bond):
    rules.ids = ids
    rules.reaction["broken_bond"] = [0, 2]
    c = NS(plus=endpoint(1, 1.15, -3.), minus=endpoint(-1, 3., -2.),
           status="mismatch", connected=False)
    v = verify_dissociation(c, rules, -1.)
    assert v["verified"] and not v["matched"] and not v["bond_matched"]
    assert v["broken_bond"] == bond


def test_diffusion_requires_site_change(rules):
    rules.reaction = dict(type="diffuse")
    a, b = endpoint(1, 1.15, -3.), endpoint(-1, 1.15, -2.)
    c = NS(plus=a, minus=b, status="mismatch", connected=False)
    assert not verify_dissociation(c, rules, -1.)["verified"]
    b.structure.positions[1:, 1] += 1.
    assert verify_dissociation(c, rules, -1.)["verified"]
    b.structure.positions[1:, 1] += 11.
    assert not verify_dissociation(c, rules, -1.)["verified"]
